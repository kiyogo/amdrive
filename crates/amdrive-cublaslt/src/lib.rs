#![allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]

//! Rust cuBLASLt C-ABI library (`libcublasLt.so.11`) backed by `libcublas.so.11`
//! (`amdrive-cublas`) and `libcuda.so.1` (`amdrive-cuda`) on AMD Polaris (`gfx803`).

pub mod abi;
mod bridge;
mod kernels;

use crate::abi::*;
use crate::bridge::*;
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};

const AMDRIVE_LT_ALGO_MAGIC: u64 = 0x414D_444C_5430_3031;

#[derive(Debug, Clone)]
struct LtHandleState {
    cublas: CublasHandle,
    module: CUmodule,
    fn_copy_f32: CUfunction,
    fn_copy_f16: CUfunction,
    fn_epi_f32: CUfunction,
    fn_epi_f16: CUfunction,
}

// SAFETY: Accessed exclusively while holding the global `LtRegistry` Mutex.
unsafe impl Send for LtHandleState {}

#[derive(Debug, Clone)]
struct MatrixLayoutState {
    data_type: cudaDataType_t,
    order: cublasLtOrder_t,
    rows: u64,
    cols: u64,
    ld: i64,
    batch_count: i32,
    strided_batch_offset: i64,
    plane_offset: i64,
}

#[derive(Debug, Clone)]
struct MatmulDescState {
    compute_type: cublasComputeType_t,
    scale_type: cudaDataType_t,
    pointer_mode: cublasLtPointerMode_t,
    transa: cublasOperation_t,
    transb: cublasOperation_t,
    transc: cublasOperation_t,
    fill_mode: i32,
    epilogue: cublasLtEpilogue_t,
    bias_pointer: u64,
    bias_batch_stride: i64,
    bias_data_type: cudaDataType_t,
    bias_data_type_explicit: bool,
}

#[derive(Debug, Clone)]
struct MatmulPreferenceState {
    search_mode: u32,
    max_workspace_bytes: u64,
    reduction_scheme_mask: u32,
    min_align_a: u32,
    min_align_b: u32,
    min_align_c: u32,
    min_align_d: u32,
    max_waves_count: f32,
}

impl Default for MatmulPreferenceState {
    fn default() -> Self {
        Self {
            search_mode: 0,
            max_workspace_bytes: 0,
            reduction_scheme_mask: 0xFFFF_FFFF,
            min_align_a: 0,
            min_align_b: 0,
            min_align_c: 0,
            min_align_d: 0,
            max_waves_count: 0.0,
        }
    }
}

#[derive(Default)]
struct LtRegistry {
    handles: BTreeMap<usize, LtHandleState>,
    layouts: BTreeMap<usize, MatrixLayoutState>,
    descs: BTreeMap<usize, MatmulDescState>,
    prefs: BTreeMap<usize, MatmulPreferenceState>,
}

static REGISTRY: OnceLock<Mutex<LtRegistry>> = OnceLock::new();

fn registry() -> &'static Mutex<LtRegistry> {
    REGISTRY.get_or_init(|| Mutex::new(LtRegistry::default()))
}

fn ensure_cuda_context() -> Result<(), cublasStatus_t> {
    let mut ctx: CUcontext = ptr::null_mut();
    // SAFETY: `ctx` is writable stack storage.
    if unsafe { cu_ctx_get_current(&mut ctx) } == CUDA_SUCCESS && !ctx.is_null() {
        return Ok(());
    }
    // SAFETY: Initializing driver flags=0 is safe and idempotent.
    if unsafe { cu_init(0) } != CUDA_SUCCESS {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED);
    }
    let mut dev: CUdevice = 0;
    // SAFETY: `dev` is writable stack storage.
    if unsafe { cu_device_get(&mut dev, 0) } != CUDA_SUCCESS {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED);
    }
    // SAFETY: `ctx` is writable stack storage.
    if unsafe { cu_device_primary_ctx_retain(&mut ctx, dev) } != CUDA_SUCCESS || ctx.is_null() {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED);
    }
    // SAFETY: `ctx` came from `cu_device_primary_ctx_retain`.
    if unsafe { cu_ctx_set_current(ctx) } != CUDA_SUCCESS {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED);
    }
    Ok(())
}

unsafe fn write_attr(
    buf: *mut c_void,
    size_in_bytes: usize,
    size_written: *mut usize,
    src: &[u8],
) -> cublasStatus_t {
    if !size_written.is_null() {
        // SAFETY: Caller passes writable `size_written`.
        unsafe { *size_written = src.len() };
    }
    if buf.is_null() || size_in_bytes < src.len() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    // SAFETY: `buf` is non-null and has at least `src.len()` writable bytes.
    unsafe { ptr::copy_nonoverlapping(src.as_ptr(), buf.cast::<u8>(), src.len()) };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

unsafe fn read_exact<T: Copy>(buf: *const c_void, size_in_bytes: usize) -> Option<T> {
    if buf.is_null() || size_in_bytes < std::mem::size_of::<T>() {
        return None;
    }
    // SAFETY: Caller provides readable buffer of at least `size_of::<T>()` bytes.
    Some(unsafe { ptr::read_unaligned(buf.cast::<T>()) })
}

#[derive(Clone, Copy)]
struct MatmulPlan {
    is_row_major: bool,
    gemm_transa: cublasOperation_t,
    gemm_transb: cublasOperation_t,
    gemm_m: c_int,
    gemm_n: c_int,
    gemm_k: c_int,
    gemm_a_type: cudaDataType_t,
    gemm_b_type: cudaDataType_t,
    gemm_d_type: cudaDataType_t,
    gemm_compute: cublasComputeType_t,
    gemm_a_from_b: bool,
    gemm_lda: c_int,
    gemm_ldb: c_int,
    gemm_ldd: c_int,
    gemm_stride_a: i64,
    gemm_stride_b: i64,
    gemm_stride_d: i64,
    logical_rows: u32,
    logical_cols: u32,
    c_ld: c_int,
    c_stride: i64,
    d_elem_bytes: u64,
    batch_count: i32,
    epilogue_flags: u32,
    bias_elem_bytes: u64,
}

fn normalize_op(op: cublasOperation_t) -> Result<cublasOperation_t, cublasStatus_t> {
    match op {
        cublasOperation_t::CUBLAS_OP_N => Ok(cublasOperation_t::CUBLAS_OP_N),
        // All currently supported types (FP32, FP16) are real, so conjugate transpose == transpose.
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => {
            Ok(cublasOperation_t::CUBLAS_OP_T)
        }
        _ => Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE),
    }
}

fn elem_bytes(dt: cudaDataType_t) -> Option<u64> {
    match dt {
        cudaDataType_t::CUDA_R_32F => Some(4),
        cudaDataType_t::CUDA_R_16F => Some(2),
        _ => None,
    }
}

fn is_f32_compute(ct: cublasComputeType_t) -> bool {
    matches!(
        ct.0,
        68 | 69 | 74 | 0 // CUBLAS_COMPUTE_32F, 32F_PEDANTIC, 32F_FAST_16F, legacy CUDA_R_32F
    )
}

fn is_f16_compute(ct: cublasComputeType_t) -> bool {
    matches!(
        ct.0,
        64 | 65 | 2 // CUBLAS_COMPUTE_16F, 16F_PEDANTIC, legacy CUDA_R_16F
    )
}

fn validate_layout_ld(l: &MatrixLayoutState) -> Result<c_int, cublasStatus_t> {
    let min_ld = match l.order {
        cublasLtOrder_t::CUBLASLT_ORDER_COL => l.rows,
        cublasLtOrder_t::CUBLASLT_ORDER_ROW => l.cols,
        _ => return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED),
    };
    if l.ld < 0 || (l.ld as u64) < min_ld {
        return Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE);
    }
    if l.rows > c_int::MAX as u64 || l.cols > c_int::MAX as u64 || l.ld > c_int::MAX as i64 {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED);
    }
    Ok(l.ld as c_int)
}

fn validate_and_plan_matmul(
    desc: &MatmulDescState,
    a: &MatrixLayoutState,
    b: &MatrixLayoutState,
    c: Option<&MatrixLayoutState>,
    d: &MatrixLayoutState,
) -> Result<MatmulPlan, cublasStatus_t> {
    if !matches!(
        desc.pointer_mode,
        cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_HOST
            | cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_DEVICE
    ) {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED);
    }
    if desc.transc != cublasOperation_t::CUBLAS_OP_N {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED);
    }

    let order = d.order;
    if order != cublasLtOrder_t::CUBLASLT_ORDER_COL && order != cublasLtOrder_t::CUBLASLT_ORDER_ROW
    {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED);
    }
    if a.order != order || b.order != order {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED);
    }
    if let Some(cl) = c
        && cl.order != order
    {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED);
    }

    let lda = validate_layout_ld(a)?;
    let ldb = validate_layout_ld(b)?;
    let ldd = validate_layout_ld(d)?;
    let (c_ld, c_stride) = if let Some(cl) = c {
        (validate_layout_ld(cl)?, cl.strided_batch_offset)
    } else {
        (ldd, d.strided_batch_offset)
    };

    let ta = normalize_op(desc.transa)?;
    let tb = normalize_op(desc.transb)?;

    let (m_a, k_a) = if ta == cublasOperation_t::CUBLAS_OP_N {
        (a.rows, a.cols)
    } else {
        (a.cols, a.rows)
    };
    let (k_b, n_b) = if tb == cublasOperation_t::CUBLAS_OP_N {
        (b.rows, b.cols)
    } else {
        (b.cols, b.rows)
    };
    if m_a != d.rows || n_b != d.cols || k_a != k_b {
        return Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE);
    }
    if let Some(cl) = c {
        if cl.rows != d.rows || cl.cols != d.cols {
            return Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE);
        }
        if cl.data_type != d.data_type {
            return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED);
        }
    }

    if a.batch_count < 0 || b.batch_count < 0 || d.batch_count < 0 {
        return Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE);
    }
    if a.batch_count != d.batch_count || b.batch_count != d.batch_count {
        return Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE);
    }
    if let Some(cl) = c
        && cl.batch_count != d.batch_count
    {
        return Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE);
    }

    // Supported matrix + compute + scale types (honestly reject INT8, BF16, FP64, FP8).
    let f32_ct = is_f32_compute(desc.compute_type);
    let f16_ct = is_f16_compute(desc.compute_type);
    if !f32_ct && !f16_ct {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED);
    }
    if desc.scale_type != cudaDataType_t::CUDA_R_32F
        && !(f16_ct && desc.scale_type == cudaDataType_t::CUDA_R_16F)
    {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED);
    }

    let gemm_compute = match (a.data_type, b.data_type, d.data_type) {
        (cudaDataType_t::CUDA_R_32F, cudaDataType_t::CUDA_R_32F, cudaDataType_t::CUDA_R_32F)
            if f32_ct =>
        {
            cublasComputeType_t::CUBLAS_COMPUTE_32F
        }
        (cudaDataType_t::CUDA_R_16F, cudaDataType_t::CUDA_R_16F, cudaDataType_t::CUDA_R_32F)
            if f32_ct =>
        {
            cublasComputeType_t::CUBLAS_COMPUTE_32F
        }
        (cudaDataType_t::CUDA_R_16F, cudaDataType_t::CUDA_R_16F, cudaDataType_t::CUDA_R_16F)
            if f32_ct =>
        {
            cublasComputeType_t::CUBLAS_COMPUTE_32F
        }
        (cudaDataType_t::CUDA_R_16F, cudaDataType_t::CUDA_R_16F, cudaDataType_t::CUDA_R_16F)
            if f16_ct =>
        {
            cublasComputeType_t::CUBLAS_COMPUTE_16F
        }
        _ => return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED),
    };

    let d_bytes = elem_bytes(d.data_type).ok_or(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED)?;

    // Epilogue validation: DEFAULT, RELU, BIAS, RELU_BIAS
    let (epi_flags, bias_bytes) = match desc.epilogue {
        cublasLtEpilogue_t::CUBLASLT_EPILOGUE_DEFAULT => (0u32, 0u64),
        cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU => (2u32, 0u64),
        cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS
        | cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU_BIAS => {
            let bias_dt = if desc.bias_data_type_explicit {
                desc.bias_data_type
            } else {
                d.data_type
            };
            let b_bit = match bias_dt {
                cudaDataType_t::CUDA_R_32F => 1u32,
                cudaDataType_t::CUDA_R_16F => 4u32,
                _ => return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED),
            };
            let b_elem = elem_bytes(bias_dt).ok_or(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED)?;
            let relu_bit = if desc.epilogue == cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU_BIAS {
                2u32
            } else {
                0u32
            };
            (b_bit | relu_bit, b_elem)
        }
        _ => return Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED),
    };

    let is_row = order == cublasLtOrder_t::CUBLASLT_ORDER_ROW;
    let (
        gemm_transa,
        gemm_transb,
        gemm_m,
        gemm_n,
        gemm_a_type,
        gemm_b_type,
        gemm_lda,
        gemm_ldb,
        gemm_stride_a,
        gemm_stride_b,
        gemm_a_from_b,
    ) = if is_row {
        // Row-major D = op(A)*op(B) is identical in memory to Col-major D^T = op(B)^T * op(A)^T.
        (
            tb,
            ta,
            d.cols as c_int,
            d.rows as c_int,
            b.data_type,
            a.data_type,
            ldb,
            lda,
            b.strided_batch_offset,
            a.strided_batch_offset,
            true,
        )
    } else {
        (
            ta,
            tb,
            d.rows as c_int,
            d.cols as c_int,
            a.data_type,
            b.data_type,
            lda,
            ldb,
            a.strided_batch_offset,
            b.strided_batch_offset,
            false,
        )
    };

    Ok(MatmulPlan {
        is_row_major: is_row,
        gemm_transa,
        gemm_transb,
        gemm_m,
        gemm_n,
        gemm_k: k_a as c_int,
        gemm_a_type,
        gemm_b_type,
        gemm_d_type: d.data_type,
        gemm_compute,
        gemm_a_from_b,
        gemm_lda,
        gemm_ldb,
        gemm_ldd: ldd,
        gemm_stride_a,
        gemm_stride_b,
        gemm_stride_d: d.strided_batch_offset,
        logical_rows: d.rows as u32,
        logical_cols: d.cols as u32,
        c_ld,
        c_stride,
        d_elem_bytes: d_bytes,
        batch_count: d.batch_count,
        epilogue_flags: epi_flags,
        bias_elem_bytes: bias_bytes,
    })
}

fn offset_device_ptr(base: u64, elem_offset: i64, elem_bytes: u64) -> Option<u64> {
    let byte_delta = i128::from(elem_offset).checked_mul(i128::from(elem_bytes))?;
    let addr = i128::from(base).checked_add(byte_delta)?;
    u64::try_from(addr).ok()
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

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - half_exp);
        let round_bit = (m >> 12) & 1;
        return sign | (((m >> 13) + round_bit) as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let rounded = (((half_exp as u32) << 10) | (mant >> 13)) + round_bit;
    sign | (rounded as u16)
}

#[unsafe(no_mangle)]
pub extern "C" fn cublasLtGetVersion() -> usize {
    AMDRIVE_CUBLASLT_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn cublasLtGetCudartVersion() -> usize {
    AMDRIVE_CUDART_VERSION_FOR_LT
}

#[unsafe(no_mangle)]
pub extern "C" fn cublasLtGetStatusName(status: cublasStatus_t) -> *const c_char {
    let s: &'static CStr = match status {
        cublasStatus_t::CUBLAS_STATUS_SUCCESS => c"CUBLAS_STATUS_SUCCESS",
        cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED => c"CUBLAS_STATUS_NOT_INITIALIZED",
        cublasStatus_t::CUBLAS_STATUS_ALLOC_FAILED => c"CUBLAS_STATUS_ALLOC_FAILED",
        cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE => c"CUBLAS_STATUS_INVALID_VALUE",
        cublasStatus_t::CUBLAS_STATUS_ARCH_MISMATCH => c"CUBLAS_STATUS_ARCH_MISMATCH",
        cublasStatus_t::CUBLAS_STATUS_MAPPING_ERROR => c"CUBLAS_STATUS_MAPPING_ERROR",
        cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED => c"CUBLAS_STATUS_EXECUTION_FAILED",
        cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR => c"CUBLAS_STATUS_INTERNAL_ERROR",
        cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED => c"CUBLAS_STATUS_NOT_SUPPORTED",
        _ => c"CUBLAS_STATUS_UNKNOWN",
    };
    s.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn cublasLtGetStatusString(status: cublasStatus_t) -> *const c_char {
    cublasLtGetStatusName(status)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtCreate(lightHandle: *mut cublasLtHandle_t) -> cublasStatus_t {
    if lightHandle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if let Err(e) = ensure_cuda_context() {
        return e;
    }

    let mut cublas: CublasHandle = ptr::null_mut();
    // SAFETY: `cublas` is writable stack storage.
    let rc = unsafe { cublas_create(&mut cublas) };
    if rc != cublasStatus_t::CUBLAS_STATUS_SUCCESS || cublas.is_null() {
        return if rc == cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR
        } else {
            rc
        };
    }

    let mut module: CUmodule = ptr::null_mut();
    // SAFETY: `cublaslt_kernels_ptx` returns a static NUL-terminated PTX 7.0 string.
    if unsafe { cu_module_load_data(&mut module, kernels::cublaslt_kernels_ptx().as_ptr().cast()) }
        != CUDA_SUCCESS
        || module.is_null()
    {
        // SAFETY: Clean up created `cublas` handle on failure.
        let _ = unsafe { cublas_destroy(cublas) };
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    }

    let mut fn_copy_f32: CUfunction = ptr::null_mut();
    let mut fn_copy_f16: CUfunction = ptr::null_mut();
    let mut fn_epi_f32: CUfunction = ptr::null_mut();
    let mut fn_epi_f16: CUfunction = ptr::null_mut();
    // SAFETY: `module` is valid and all kernel names are static C strings.
    let load_ok = unsafe {
        cu_module_get_function(&mut fn_copy_f32, module, c"amdrive_lt_copy2d_f32".as_ptr())
            == CUDA_SUCCESS
            && cu_module_get_function(&mut fn_copy_f16, module, c"amdrive_lt_copy2d_f16".as_ptr())
                == CUDA_SUCCESS
            && cu_module_get_function(&mut fn_epi_f32, module, c"amdrive_lt_epilogue_f32".as_ptr())
                == CUDA_SUCCESS
            && cu_module_get_function(&mut fn_epi_f16, module, c"amdrive_lt_epilogue_f16".as_ptr())
                == CUDA_SUCCESS
    };
    if !load_ok {
        // SAFETY: Roll back loaded module and cublas handle.
        unsafe {
            let _ = cu_module_unload(module);
            let _ = cublas_destroy(cublas);
        }
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    }

    // SAFETY: Zero-sized dummy context struct boxed and owned until `cublasLtDestroy`.
    let raw_handle = Box::into_raw(Box::new([0u8; 8])) as cublasLtHandle_t;
    let Ok(mut reg) = registry().lock() else {
        // SAFETY: Reclaim allocation and roll back resources on lock poison.
        unsafe {
            drop(Box::from_raw(raw_handle.cast::<[u8; 8]>()));
            let _ = cu_module_unload(module);
            let _ = cublas_destroy(cublas);
        }
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    reg.handles.insert(
        raw_handle as usize,
        LtHandleState {
            cublas,
            module,
            fn_copy_f32,
            fn_copy_f16,
            fn_epi_f32,
            fn_epi_f16,
        },
    );
    // SAFETY: `lightHandle` is non-null and writable.
    unsafe { *lightHandle = raw_handle };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtDestroy(lightHandle: cublasLtHandle_t) -> cublasStatus_t {
    if lightHandle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let state = {
        let Ok(mut reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        reg.handles.remove(&(lightHandle as usize))
    };
    let Some(st) = state else {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    };
    // SAFETY: `lightHandle` was allocated by `cublasLtCreate`, and `module`/`cublas` belong to it.
    unsafe {
        drop(Box::from_raw(lightHandle.cast::<[u8; 8]>()));
        let _ = cu_module_unload(st.module);
        cublas_destroy(st.cublas)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatrixLayoutCreate(
    matLayout: *mut cublasLtMatrixLayout_t,
    dataType: cudaDataType_t,
    rows: u64,
    cols: u64,
    ld: i64,
) -> cublasStatus_t {
    if matLayout.is_null() || ld < 0 {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let raw = Box::into_raw(Box::new(cublasLtMatrixLayoutOpaque_t { data: [0u64; 8] }));
    let Ok(mut reg) = registry().lock() else {
        // SAFETY: `raw` was just allocated by `Box::into_raw`.
        unsafe { drop(Box::from_raw(raw)) };
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    reg.layouts.insert(
        raw as usize,
        MatrixLayoutState {
            data_type: dataType,
            order: cublasLtOrder_t::CUBLASLT_ORDER_COL,
            rows,
            cols,
            ld,
            batch_count: 1,
            strided_batch_offset: 0,
            plane_offset: 0,
        },
    );
    // SAFETY: Caller passes valid writable `matLayout`.
    unsafe { *matLayout = raw };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatrixLayoutDestroy(
    matLayout: cublasLtMatrixLayout_t,
) -> cublasStatus_t {
    if matLayout.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let removed = {
        let Ok(mut reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        reg.layouts.remove(&(matLayout as usize))
    };
    if removed.is_none() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    // SAFETY: `matLayout` came from `cublasLtMatrixLayoutCreate` and was removed from registry.
    unsafe { drop(Box::from_raw(matLayout)) };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatrixLayoutSetAttribute(
    matLayout: cublasLtMatrixLayout_t,
    attr: cublasLtMatrixLayoutAttribute_t,
    buf: *const c_void,
    sizeInBytes: usize,
) -> cublasStatus_t {
    if matLayout.is_null() || buf.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let Ok(mut reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.layouts.get_mut(&(matLayout as usize)) else {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    };
    // SAFETY: `read_exact` checks `buf` non-null and `sizeInBytes`.
    unsafe {
        match attr {
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_TYPE => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.data_type = cudaDataType_t(v);
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_ORDER => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.order = cublasLtOrder_t(v);
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_ROWS => {
                let Some(v) = read_exact::<u64>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.rows = v;
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_COLS => {
                let Some(v) = read_exact::<u64>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.cols = v;
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_LD => {
                let Some(v) = read_exact::<i64>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                if v < 0 {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                }
                st.ld = v;
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                if v < 0 {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                }
                st.batch_count = v;
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET => {
                let Some(v) = read_exact::<i64>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.strided_batch_offset = v;
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET => {
                let Some(v) = read_exact::<i64>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.plane_offset = v;
            }
            _ => return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
        }
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatrixLayoutGetAttribute(
    matLayout: cublasLtMatrixLayout_t,
    attr: cublasLtMatrixLayoutAttribute_t,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> cublasStatus_t {
    if matLayout.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let Ok(reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.layouts.get(&(matLayout as usize)) else {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    };
    // SAFETY: `write_attr` validates buffer size and nullability before writing.
    unsafe {
        match attr {
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_TYPE => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.data_type.0.to_ne_bytes())
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_ORDER => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.order.0.to_ne_bytes())
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_ROWS => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.rows.to_ne_bytes())
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_COLS => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.cols.to_ne_bytes())
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_LD => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.ld.to_ne_bytes())
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.batch_count.to_ne_bytes())
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET => {
                write_attr(
                    buf,
                    sizeInBytes,
                    sizeWritten,
                    &st.strided_batch_offset.to_ne_bytes(),
                )
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET => write_attr(
                buf,
                sizeInBytes,
                sizeWritten,
                &st.plane_offset.to_ne_bytes(),
            ),
            _ => cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulDescCreate(
    matmulDesc: *mut cublasLtMatmulDesc_t,
    computeType: cublasComputeType_t,
    scaleType: cudaDataType_t,
) -> cublasStatus_t {
    if matmulDesc.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let raw = Box::into_raw(Box::new(cublasLtMatmulDescOpaque_t { data: [0u64; 32] }));
    let Ok(mut reg) = registry().lock() else {
        // SAFETY: `raw` was just allocated.
        unsafe { drop(Box::from_raw(raw)) };
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    reg.descs.insert(
        raw as usize,
        MatmulDescState {
            compute_type: computeType,
            scale_type: scaleType,
            pointer_mode: cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_HOST,
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_N,
            transc: cublasOperation_t::CUBLAS_OP_N,
            fill_mode: 0,
            epilogue: cublasLtEpilogue_t::CUBLASLT_EPILOGUE_DEFAULT,
            bias_pointer: 0,
            bias_batch_stride: 0,
            bias_data_type: scaleType,
            bias_data_type_explicit: false,
        },
    );
    // SAFETY: Caller passes writable `matmulDesc`.
    unsafe { *matmulDesc = raw };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulDescDestroy(
    matmulDesc: cublasLtMatmulDesc_t,
) -> cublasStatus_t {
    if matmulDesc.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let removed = {
        let Ok(mut reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        reg.descs.remove(&(matmulDesc as usize))
    };
    if removed.is_none() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    // SAFETY: `matmulDesc` came from `cublasLtMatmulDescCreate` and was removed from registry.
    unsafe { drop(Box::from_raw(matmulDesc)) };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulDescSetAttribute(
    matmulDesc: cublasLtMatmulDesc_t,
    attr: cublasLtMatmulDescAttributes_t,
    buf: *const c_void,
    sizeInBytes: usize,
) -> cublasStatus_t {
    if matmulDesc.is_null() || buf.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let Ok(mut reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.descs.get_mut(&(matmulDesc as usize)) else {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    };
    // SAFETY: `read_exact` checks `buf` non-null and `sizeInBytes`.
    unsafe {
        match attr {
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_COMPUTE_TYPE => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.compute_type = cublasComputeType_t(v);
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_SCALE_TYPE => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.scale_type = cudaDataType_t(v);
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_POINTER_MODE => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.pointer_mode = cublasLtPointerMode_t(v);
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.transa = cublasOperation_t(v);
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.transb = cublasOperation_t(v);
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSC => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.transc = cublasOperation_t(v);
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FILL_MODE => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.fill_mode = v;
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE => {
                let Some(v) = read_exact::<u32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.epilogue = cublasLtEpilogue_t(v);
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER => {
                let Some(v) = read_exact::<u64>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.bias_pointer = v;
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE => {
                let Some(v) = read_exact::<i64>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.bias_batch_stride = v;
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE => {
                let Some(v) = read_exact::<i32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.bias_data_type = cudaDataType_t(v);
                st.bias_data_type_explicit = true;
            }
            _ => return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
        }
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulDescGetAttribute(
    matmulDesc: cublasLtMatmulDesc_t,
    attr: cublasLtMatmulDescAttributes_t,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> cublasStatus_t {
    if matmulDesc.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let Ok(reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.descs.get(&(matmulDesc as usize)) else {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    };
    // SAFETY: `write_attr` validates buffer size and nullability before writing.
    unsafe {
        match attr {
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_COMPUTE_TYPE => write_attr(
                buf,
                sizeInBytes,
                sizeWritten,
                &st.compute_type.0.to_ne_bytes(),
            ),
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_SCALE_TYPE => write_attr(
                buf,
                sizeInBytes,
                sizeWritten,
                &st.scale_type.0.to_ne_bytes(),
            ),
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_POINTER_MODE => write_attr(
                buf,
                sizeInBytes,
                sizeWritten,
                &st.pointer_mode.0.to_ne_bytes(),
            ),
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.transa.0.to_ne_bytes())
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.transb.0.to_ne_bytes())
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSC => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.transc.0.to_ne_bytes())
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FILL_MODE => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.fill_mode.to_ne_bytes())
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.epilogue.0.to_ne_bytes())
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER => write_attr(
                buf,
                sizeInBytes,
                sizeWritten,
                &st.bias_pointer.to_ne_bytes(),
            ),
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE => write_attr(
                buf,
                sizeInBytes,
                sizeWritten,
                &st.bias_batch_stride.to_ne_bytes(),
            ),
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE => write_attr(
                buf,
                sizeInBytes,
                sizeWritten,
                &st.bias_data_type.0.to_ne_bytes(),
            ),
            _ => cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulPreferenceCreate(
    pref: *mut cublasLtMatmulPreference_t,
) -> cublasStatus_t {
    if pref.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let raw = Box::into_raw(Box::new(cublasLtMatmulPreferenceOpaque_t {
        data: [0u64; 8],
    }));
    let Ok(mut reg) = registry().lock() else {
        // SAFETY: `raw` was just allocated.
        unsafe { drop(Box::from_raw(raw)) };
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    reg.prefs
        .insert(raw as usize, MatmulPreferenceState::default());
    // SAFETY: Caller passes writable `pref`.
    unsafe { *pref = raw };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulPreferenceDestroy(
    pref: cublasLtMatmulPreference_t,
) -> cublasStatus_t {
    if pref.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let removed = {
        let Ok(mut reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        reg.prefs.remove(&(pref as usize))
    };
    if removed.is_none() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    // SAFETY: `pref` came from `cublasLtMatmulPreferenceCreate` and was removed from registry.
    unsafe { drop(Box::from_raw(pref)) };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulPreferenceSetAttribute(
    pref: cublasLtMatmulPreference_t,
    attr: cublasLtMatmulPreferenceAttributes_t,
    buf: *const c_void,
    sizeInBytes: usize,
) -> cublasStatus_t {
    if pref.is_null() || buf.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let Ok(mut reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.prefs.get_mut(&(pref as usize)) else {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    };
    // SAFETY: `read_exact` checks `buf` non-null and `sizeInBytes`.
    unsafe {
        match attr {
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_SEARCH_MODE => {
                let Some(v) = read_exact::<u32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.search_mode = v;
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES => {
                let Some(v) = read_exact::<u64>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.max_workspace_bytes = v;
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK => {
                let Some(v) = read_exact::<u32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.reduction_scheme_mask = v;
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES => {
                let Some(v) = read_exact::<u32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.min_align_a = v;
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES => {
                let Some(v) = read_exact::<u32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.min_align_b = v;
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES => {
                let Some(v) = read_exact::<u32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.min_align_c = v;
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES => {
                let Some(v) = read_exact::<u32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.min_align_d = v;
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT => {
                let Some(v) = read_exact::<f32>(buf, sizeInBytes) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                st.max_waves_count = v;
            }
            _ => return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
        }
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulPreferenceGetAttribute(
    pref: cublasLtMatmulPreference_t,
    attr: cublasLtMatmulPreferenceAttributes_t,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> cublasStatus_t {
    if pref.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let Ok(reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.prefs.get(&(pref as usize)) else {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    };
    // SAFETY: `write_attr` checks `buf` non-null and `sizeInBytes`.
    unsafe {
        match attr {
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_SEARCH_MODE => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.search_mode.to_ne_bytes())
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES => {
                write_attr(
                    buf,
                    sizeInBytes,
                    sizeWritten,
                    &st.max_workspace_bytes.to_ne_bytes(),
                )
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK => {
                write_attr(
                    buf,
                    sizeInBytes,
                    sizeWritten,
                    &st.reduction_scheme_mask.to_ne_bytes(),
                )
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.min_align_a.to_ne_bytes())
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.min_align_b.to_ne_bytes())
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.min_align_c.to_ne_bytes())
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES => {
                write_attr(buf, sizeInBytes, sizeWritten, &st.min_align_d.to_ne_bytes())
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT => {
                write_attr(
                    buf,
                    sizeInBytes,
                    sizeWritten,
                    &st.max_waves_count.to_ne_bytes(),
                )
            }
            _ => cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulAlgoGetHeuristic(
    lightHandle: cublasLtHandle_t,
    operationDesc: cublasLtMatmulDesc_t,
    Adesc: cublasLtMatrixLayout_t,
    Bdesc: cublasLtMatrixLayout_t,
    Cdesc: cublasLtMatrixLayout_t,
    Ddesc: cublasLtMatrixLayout_t,
    preference: cublasLtMatmulPreference_t,
    requestedAlgoCount: c_int,
    heuristicResultsArray: *mut cublasLtMatmulHeuristicResult_t,
    returnAlgoCount: *mut c_int,
) -> cublasStatus_t {
    if !returnAlgoCount.is_null() {
        // SAFETY: Caller passes writable `returnAlgoCount`.
        unsafe { *returnAlgoCount = 0 };
    }
    if lightHandle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if operationDesc.is_null()
        || Adesc.is_null()
        || Bdesc.is_null()
        || Ddesc.is_null()
        || requestedAlgoCount <= 0
        || heuristicResultsArray.is_null()
        || returnAlgoCount.is_null()
    {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }

    let plan = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        if !reg.handles.contains_key(&(lightHandle as usize)) {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        }
        if !preference.is_null() && !reg.prefs.contains_key(&(preference as usize)) {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        }
        let Some(desc) = reg.descs.get(&(operationDesc as usize)) else {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        };
        let Some(a) = reg.layouts.get(&(Adesc as usize)) else {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        };
        let Some(b) = reg.layouts.get(&(Bdesc as usize)) else {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        };
        let c_opt = if Cdesc.is_null() {
            None
        } else {
            let Some(cl) = reg.layouts.get(&(Cdesc as usize)) else {
                return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
            };
            Some(cl)
        };
        let Some(d) = reg.layouts.get(&(Ddesc as usize)) else {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        };
        match validate_and_plan_matmul(desc, a, b, c_opt, d) {
            Ok(p) => p,
            Err(e) => return e,
        }
    };

    let algo_tag = ((plan.gemm_d_type.0 as u64) & 0xFFFF)
        | (((plan.gemm_compute.0 as u64) & 0xFFFF) << 16)
        | (u64::from(plan.is_row_major) << 32);
    let result = cublasLtMatmulHeuristicResult_t {
        algo: cublasLtMatmulAlgo_t {
            data: [AMDRIVE_LT_ALGO_MAGIC, algo_tag, 0, 0, 0, 0, 0, 0],
        },
        workspaceSize: 0,
        state: cublasStatus_t::CUBLAS_STATUS_SUCCESS,
        wavesCount: 1.0,
        reserved: [0; 4],
    };
    // SAFETY: Caller passes writable `heuristicResultsArray` (>= 1) and `returnAlgoCount`.
    unsafe {
        *heuristicResultsArray = result;
        *returnAlgoCount = 1;
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmul(
    lightHandle: cublasLtHandle_t,
    computeDesc: cublasLtMatmulDesc_t,
    alpha: *const c_void,
    A: *const c_void,
    Adesc: cublasLtMatrixLayout_t,
    B: *const c_void,
    Bdesc: cublasLtMatrixLayout_t,
    beta: *const c_void,
    C: *const c_void,
    Cdesc: cublasLtMatrixLayout_t,
    D: *mut c_void,
    Ddesc: cublasLtMatrixLayout_t,
    algo: *const cublasLtMatmulAlgo_t,
    _workspace: *mut c_void,
    _workspaceSizeInBytes: usize,
    stream: cudaStream_t,
) -> cublasStatus_t {
    if lightHandle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if computeDesc.is_null()
        || alpha.is_null()
        || beta.is_null()
        || Adesc.is_null()
        || Bdesc.is_null()
        || Ddesc.is_null()
    {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if !algo.is_null() {
        // SAFETY: Caller provides readable `cublasLtMatmulAlgo_t`.
        let magic = unsafe { (*algo).data[0] };
        if magic != 0 && magic != AMDRIVE_LT_ALGO_MAGIC {
            return cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED;
        }
    }

    let (handle_st, desc_st, plan) = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        let Some(hst) = reg.handles.get(&(lightHandle as usize)).cloned() else {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        let Some(dst) = reg.descs.get(&(computeDesc as usize)).cloned() else {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        };
        let Some(al) = reg.layouts.get(&(Adesc as usize)) else {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        };
        let Some(bl) = reg.layouts.get(&(Bdesc as usize)) else {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        };
        let c_opt = if Cdesc.is_null() {
            None
        } else {
            let Some(cl) = reg.layouts.get(&(Cdesc as usize)) else {
                return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
            };
            Some(cl)
        };
        let Some(dl) = reg.layouts.get(&(Ddesc as usize)) else {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        };
        let plan = match validate_and_plan_matmul(&dst, al, bl, c_opt, dl) {
            Ok(p) => p,
            Err(e) => return e,
        };
        (hst, dst, plan)
    };

    if plan.batch_count == 0 || plan.gemm_m == 0 || plan.gemm_n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    if A.is_null() || B.is_null() || D.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if (plan.epilogue_flags & 5) != 0 && desc_st.bias_pointer == 0 {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }

    let (alpha_f32, beta_f32, alpha_f16, beta_f16): (f32, f32, u16, u16) = match desc_st
        .pointer_mode
    {
        cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_HOST => {
            if desc_st.scale_type == cudaDataType_t::CUDA_R_16F {
                // SAFETY: Host `alpha` and `beta` are `u16` (`__half`).
                let (ah, bh) = unsafe { (*alpha.cast::<u16>(), *beta.cast::<u16>()) };
                (f16_bits_to_f32(ah), f16_bits_to_f32(bh), ah, bh)
            } else {
                // SAFETY: Host `alpha` and `beta` are `f32`.
                let (af, bf) = unsafe { (*alpha.cast::<f32>(), *beta.cast::<f32>()) };
                (af, bf, f32_to_f16_bits(af), f32_to_f16_bits(bf))
            }
        }
        cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_DEVICE => {
            if desc_st.scale_type == cudaDataType_t::CUDA_R_16F {
                let (mut ah, mut bh) = (0u16, 0u16);
                // SAFETY: `alpha` and `beta` are device pointers to 2-byte scalars.
                if unsafe {
                    cu_memcpy_dtoh((&mut ah as *mut u16).cast(), alpha as u64, 2) != CUDA_SUCCESS
                        || cu_memcpy_dtoh((&mut bh as *mut u16).cast(), beta as u64, 2)
                            != CUDA_SUCCESS
                } {
                    return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
                }
                (f16_bits_to_f32(ah), f16_bits_to_f32(bh), ah, bh)
            } else {
                let (mut af, mut bf) = (0.0f32, 0.0f32);
                // SAFETY: `alpha` and `beta` are device pointers to 4-byte scalars.
                if unsafe {
                    cu_memcpy_dtoh((&mut af as *mut f32).cast(), alpha as u64, 4) != CUDA_SUCCESS
                        || cu_memcpy_dtoh((&mut bf as *mut f32).cast(), beta as u64, 4)
                            != CUDA_SUCCESS
                } {
                    return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
                }
                (af, bf, f32_to_f16_bits(af), f32_to_f16_bits(bf))
            }
        }
        _ => return cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
    };

    if beta_f32 != 0.0 && C.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }

    // Bind stream on backing cuBLAS handle before launching copy/GEMM/epilogue.
    // SAFETY: `handle_st.cublas` came from `cublas_create`.
    let rc_stream = unsafe { cublas_set_stream(handle_st.cublas, stream) };
    if rc_stream != cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return rc_stream;
    }

    // If C != D and beta != 0, preserve C and stage C -> D on GPU before in-place accumulation.
    let c_addr = C as u64;
    let d_addr = D as u64;
    if beta_f32 != 0.0 && !C.is_null() && c_addr != d_addr {
        let contiguous_dim = plan.gemm_m as u32;
        let outer_dim = plan.gemm_n as u32;
        let same_layout = plan.c_ld == plan.gemm_ldd && plan.c_stride == plan.gemm_stride_d;
        let packed = same_layout && plan.c_ld as u32 == contiguous_dim;
        if packed && plan.batch_count == 1 {
            let bytes = usize::try_from(
                u64::from(contiguous_dim) * u64::from(outer_dim) * plan.d_elem_bytes,
            )
            .unwrap_or(0);
            if bytes > 0 {
                // SAFETY: Validated non-zero device addresses and stream.
                if unsafe { cu_memcpy_dtod_async(d_addr, c_addr, bytes, stream) } != CUDA_SUCCESS {
                    return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
                }
            }
        } else {
            let copy_fn = if plan.d_elem_bytes == 4 {
                handle_st.fn_copy_f32
            } else {
                handle_st.fn_copy_f16
            };
            let gx = contiguous_dim.div_ceil(16);
            let gy = outer_dim.div_ceil(16);
            for b in 0..i64::from(plan.batch_count) {
                let Some(cb) = offset_device_ptr(c_addr, b * plan.c_stride, plan.d_elem_bytes)
                else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                let Some(db) = offset_device_ptr(d_addr, b * plan.gemm_stride_d, plan.d_elem_bytes)
                else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                let mut p_c = cb;
                let mut p_d = db;
                let mut p_dim0 = contiguous_dim;
                let mut p_dim1 = outer_dim;
                let mut p_ldc = plan.c_ld as u32;
                let mut p_ldd = plan.gemm_ldd as u32;
                let mut params: [*mut c_void; 6] = [
                    (&mut p_c as *mut u64).cast(),
                    (&mut p_d as *mut u64).cast(),
                    (&mut p_dim0 as *mut u32).cast(),
                    (&mut p_dim1 as *mut u32).cast(),
                    (&mut p_ldc as *mut u32).cast(),
                    (&mut p_ldd as *mut u32).cast(),
                ];
                // SAFETY: Parameter layout matches `amdrive_lt_copy2d_*`.
                if unsafe {
                    cu_launch_kernel(
                        copy_fn,
                        gx,
                        gy,
                        1,
                        16,
                        16,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                } != CUDA_SUCCESS
                {
                    return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
                }
            }
        }
    }

    let (gemm_a, gemm_b) = if plan.gemm_a_from_b { (B, A) } else { (A, B) };
    let (alpha_ptr, beta_ptr): (*const c_void, *const c_void) = if is_f16_compute(plan.gemm_compute)
    {
        (
            (&alpha_f16 as *const u16).cast(),
            (&beta_f16 as *const u16).cast(),
        )
    } else {
        (
            (&alpha_f32 as *const f32).cast(),
            (&beta_f32 as *const f32).cast(),
        )
    };

    // SAFETY: All matrix dimensions, strides, types, and scalar pointers are validated.
    let rc_gemm = unsafe {
        cublas_gemm_strided_batched_ex(
            handle_st.cublas,
            plan.gemm_transa,
            plan.gemm_transb,
            plan.gemm_m,
            plan.gemm_n,
            plan.gemm_k,
            alpha_ptr,
            gemm_a,
            plan.gemm_a_type,
            plan.gemm_lda,
            plan.gemm_stride_a,
            gemm_b,
            plan.gemm_b_type,
            plan.gemm_ldb,
            plan.gemm_stride_b,
            beta_ptr,
            D,
            plan.gemm_d_type,
            plan.gemm_ldd,
            plan.gemm_stride_d,
            plan.batch_count,
            plan.gemm_compute,
            -1,
        )
    };
    if rc_gemm != cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return rc_gemm;
    }

    if plan.epilogue_flags != 0 {
        let epi_fn = if plan.d_elem_bytes == 4 {
            handle_st.fn_epi_f32
        } else {
            handle_st.fn_epi_f16
        };
        let (stride_row, stride_col) = if plan.is_row_major {
            (plan.gemm_ldd as u32, 1u32)
        } else {
            (1u32, plan.gemm_ldd as u32)
        };
        let gx = plan.logical_rows.div_ceil(16);
        let gy = plan.logical_cols.div_ceil(16);
        for b in 0..i64::from(plan.batch_count) {
            let Some(db) = offset_device_ptr(d_addr, b * plan.gemm_stride_d, plan.d_elem_bytes)
            else {
                return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
            };
            let bb = if (plan.epilogue_flags & 5) != 0 {
                let Some(ptr) = offset_device_ptr(
                    desc_st.bias_pointer,
                    b * desc_st.bias_batch_stride,
                    plan.bias_elem_bytes,
                ) else {
                    return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
                };
                ptr
            } else {
                0
            };
            let mut p_d = db;
            let mut p_bias = bb;
            let mut p_rows = plan.logical_rows;
            let mut p_cols = plan.logical_cols;
            let mut p_srow = stride_row;
            let mut p_scol = stride_col;
            let mut p_flags = plan.epilogue_flags;
            let mut params: [*mut c_void; 7] = [
                (&mut p_d as *mut u64).cast(),
                (&mut p_bias as *mut u64).cast(),
                (&mut p_rows as *mut u32).cast(),
                (&mut p_cols as *mut u32).cast(),
                (&mut p_srow as *mut u32).cast(),
                (&mut p_scol as *mut u32).cast(),
                (&mut p_flags as *mut u32).cast(),
            ];
            // SAFETY: Parameter layout matches `amdrive_lt_epilogue_*`.
            if unsafe {
                cu_launch_kernel(
                    epi_fn,
                    gx,
                    gy,
                    1,
                    16,
                    16,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            } != CUDA_SUCCESS
            {
                return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
            }
        }
    }

    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[cfg(all(test, feature = "static-driver"))]
mod tests {
    use super::*;
    use amdrive_cuda::abi::{CUresult, CUstream};
    use amdrive_cuda::{
        cuCtxSynchronize, cuDeviceGetCount, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2,
        cuMemcpyHtoD_v2, cuStreamCreate, cuStreamDestroy_v2, cuStreamSynchronize,
        current_context_gpu_telemetry,
    };

    fn lcg_f32(mut x: u32, n: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.push((((x & 0xFF) as i32) - 128) as f32 / scale);
        }
        out
    }

    #[test]
    fn cublaslt_lifecycle_heuristics_and_gpu_matmul_epilogues_live_rx590() {
        assert_eq!(cublasLtGetVersion(), AMDRIVE_CUBLASLT_VERSION);
        assert_eq!(cublasLtGetCudartVersion(), AMDRIVE_CUDART_VERSION_FOR_LT);

        let mut lt: cublasLtHandle_t = ptr::null_mut();
        assert_eq!(
            unsafe { cublasLtCreate(&mut lt) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
        assert!(!lt.is_null());

        let mut cnt = 0;
        assert_eq!(
            unsafe { cuDeviceGetCount(&mut cnt) },
            CUresult::CUDA_SUCCESS
        );
        assert!(cnt >= 1);

        // 1. Attribute set/get roundtrips & preference lifecycle
        let mut pref: cublasLtMatmulPreference_t = ptr::null_mut();
        assert_eq!(
            unsafe { cublasLtMatmulPreferenceCreate(&mut pref) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
        let max_ws = 4 * 1024 * 1024u64;
        assert_eq!(
            unsafe {
                cublasLtMatmulPreferenceSetAttribute(
                    pref,
                    cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&max_ws as *const u64).cast(),
                    8,
                )
            },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
        let mut got_ws = 0u64;
        let mut written = 0usize;
        assert_eq!(
            unsafe {
                cublasLtMatmulPreferenceGetAttribute(
                    pref,
                    cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&mut got_ws as *mut u64).cast(),
                    8,
                    &mut written,
                )
            },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(got_ws, max_ws);
        assert_eq!(written, 8);

        // 2. Honest rejection of unsupported dtypes (INT8, BF16) and unsupported epilogue/order
        unsafe {
            let (mut d_bad, mut a_bad, mut b_bad, mut dd_bad) = (
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            assert_eq!(
                cublasLtMatmulDescCreate(
                    &mut d_bad,
                    cublasComputeType_t::CUBLAS_COMPUTE_32I,
                    cudaDataType_t::CUDA_R_32I
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutCreate(&mut a_bad, cudaDataType_t::CUDA_R_8I, 16, 16, 16),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutCreate(&mut b_bad, cudaDataType_t::CUDA_R_8I, 16, 16, 16),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutCreate(&mut dd_bad, cudaDataType_t::CUDA_R_32I, 16, 16, 16),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let mut heur = cublasLtMatmulHeuristicResult_t::default();
            let mut ret_cnt = -1;
            assert_eq!(
                cublasLtMatmulAlgoGetHeuristic(
                    lt,
                    d_bad,
                    a_bad,
                    b_bad,
                    dd_bad,
                    dd_bad,
                    pref,
                    1,
                    &mut heur,
                    &mut ret_cnt,
                ),
                cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED
            );
            assert_eq!(ret_cnt, 0);

            // Unsupported order (COL32) and unsupported epilogue (GELU_AUX)
            let (mut d_epi, mut a_col, mut b_col, mut d_col) = (
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            assert_eq!(
                cublasLtMatmulDescCreate(
                    &mut d_epi,
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cudaDataType_t::CUDA_R_32F
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let bad_epi = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_AUX.0;
            assert_eq!(
                cublasLtMatmulDescSetAttribute(
                    d_epi,
                    cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    (&bad_epi as *const u32).cast(),
                    4,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let mut got_epi = 0u32;
            let mut w_epi = 0usize;
            assert_eq!(
                cublasLtMatmulDescGetAttribute(
                    d_epi,
                    cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    (&mut got_epi as *mut u32).cast(),
                    4,
                    &mut w_epi,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(got_epi, bad_epi);
            assert_eq!(w_epi, 4);

            assert_eq!(
                cublasLtMatrixLayoutCreate(&mut a_col, cudaDataType_t::CUDA_R_32F, 16, 16, 16),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutCreate(&mut b_col, cudaDataType_t::CUDA_R_32F, 16, 16, 16),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutCreate(&mut d_col, cudaDataType_t::CUDA_R_32F, 16, 16, 16),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let mut got_rows = 0u64;
            assert_eq!(
                cublasLtMatrixLayoutGetAttribute(
                    a_col,
                    cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_ROWS,
                    (&mut got_rows as *mut u64).cast(),
                    8,
                    ptr::null_mut(),
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(got_rows, 16);

            ret_cnt = 99;
            assert_eq!(
                cublasLtMatmulAlgoGetHeuristic(
                    lt,
                    d_epi,
                    a_col,
                    b_col,
                    d_col,
                    d_col,
                    pref,
                    1,
                    &mut heur,
                    &mut ret_cnt,
                ),
                cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED
            );
            assert_eq!(ret_cnt, 0);

            let def_epi = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_DEFAULT.0;
            assert_eq!(
                cublasLtMatmulDescSetAttribute(
                    d_epi,
                    cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    (&def_epi as *const u32).cast(),
                    4,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let col32 = cublasLtOrder_t::CUBLASLT_ORDER_COL32.0;
            assert_eq!(
                cublasLtMatrixLayoutSetAttribute(
                    a_col,
                    cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_ORDER,
                    (&col32 as *const i32).cast(),
                    4,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            ret_cnt = 99;
            assert_eq!(
                cublasLtMatmulAlgoGetHeuristic(
                    lt,
                    d_epi,
                    a_col,
                    b_col,
                    d_col,
                    d_col,
                    pref,
                    1,
                    &mut heur,
                    &mut ret_cnt,
                ),
                cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED
            );
            assert_eq!(ret_cnt, 0);

            for lay in [d_col, b_col, a_col] {
                assert_eq!(
                    cublasLtMatrixLayoutDestroy(lay),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
            }
            assert_eq!(
                cublasLtMatmulDescDestroy(d_epi),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatmulDescDestroy(d_epi),
                cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE
            );

            assert_eq!(
                cublasLtMatrixLayoutDestroy(dd_bad),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutDestroy(b_bad),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutDestroy(a_bad),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatmulDescDestroy(d_bad),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
        }

        // 3. Strided-batched FP32 matmul across odd dims (m=35, n=29, k=41, batch=3)
        //    including out-of-place C != D, BIAS + RELU epilogue, COL and ROW layouts,
        //    and explicit non-default stream!
        let (m, n, k, batch) = (35usize, 29usize, 41usize, 3usize);
        let alpha = 1.25f32;
        let beta = -0.5f32;
        let ta = cublasOperation_t::CUBLAS_OP_T;
        let tb = cublasOperation_t::CUBLAS_OP_N;

        let mut custom_stream: CUstream = ptr::null_mut();
        assert_eq!(
            unsafe { cuStreamCreate(&mut custom_stream, 0) },
            CUresult::CUDA_SUCCESS
        );

        for is_row in [false, true] {
            let (a_rows, a_cols, lda, b_rows, b_cols, ldb, ldc, ldd) = if !is_row {
                (k, m, k + 3, k, n, k + 2, m + 5, m + 1)
            } else {
                // Stored dims for A (transa=T => A is k x m row-major => ld >= m), B (k x n row-major => ld >= n)
                (k, m, m + 3, k, n, n + 2, n + 5, n + 1)
            };
            let sa = if !is_row { lda * a_cols } else { a_rows * lda };
            let sb = if !is_row { ldb * b_cols } else { b_rows * ldb };
            let sc = if !is_row { ldc * n } else { m * ldc };
            let sd = if !is_row { ldd * n } else { m * ldd };

            let ha = lcg_f32(0x1111_0001 + u32::from(is_row), batch * sa, 32.0);
            let hb = lcg_f32(0x2222_0002 + u32::from(is_row), batch * sb, 32.0);
            let hc = lcg_f32(0x3333_0003 + u32::from(is_row), batch * sc, 32.0);
            let hbias = lcg_f32(0x4444_0004 + u32::from(is_row), batch * m, 16.0);

            let mut exp = vec![0.0f32; batch * sd];
            for b in 0..batch {
                for row in 0..m {
                    let bval = f64::from(hbias[b * m + row]);
                    for col in 0..n {
                        let mut acc = 0.0f64;
                        for p in 0..k {
                            let av = if !is_row {
                                ha[b * sa + p + row * lda] // transa=T in col-major
                            } else {
                                ha[b * sa + p * lda + row] // transa=T in row-major
                            };
                            let bv = if !is_row {
                                hb[b * sb + p + col * ldb] // transb=N in col-major
                            } else {
                                hb[b * sb + p * ldb + col] // transb=N in row-major
                            };
                            acc += f64::from(av) * f64::from(bv);
                        }
                        let c_val = if !is_row {
                            hc[b * sc + row + col * ldc]
                        } else {
                            hc[b * sc + row * ldc + col]
                        };
                        let mut out =
                            f64::from(alpha) * acc + f64::from(beta) * f64::from(c_val) + bval;
                        if out < 0.0 {
                            out = 0.0;
                        }
                        let d_idx = if !is_row {
                            b * sd + row + col * ldd
                        } else {
                            b * sd + row * ldd + col
                        };
                        exp[d_idx] = out as f32;
                    }
                }
            }

            unsafe {
                let (mut da, mut db, mut dc, mut dd, mut dbias) = (0u64, 0u64, 0u64, 0u64, 0u64);
                assert_eq!(cuMemAlloc_v2(&mut da, ha.len() * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut db, hb.len() * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut dc, hc.len() * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemAlloc_v2(&mut dd, exp.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut dbias, hbias.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(da, ha.as_ptr().cast(), ha.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(db, hb.as_ptr().cast(), hb.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dc, hc.as_ptr().cast(), hc.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dbias, hbias.as_ptr().cast(), hbias.len() * 4),
                    CUresult::CUDA_SUCCESS
                );

                let (mut desc, mut la, mut lb, mut lc, mut ld_lay) = (
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                );
                assert_eq!(
                    cublasLtMatmulDescCreate(
                        &mut desc,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        cudaDataType_t::CUDA_R_32F
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(
                    cublasLtMatmulDescSetAttribute(
                        desc,
                        cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                        (&ta.0 as *const i32).cast(),
                        4,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(
                    cublasLtMatmulDescSetAttribute(
                        desc,
                        cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                        (&tb.0 as *const i32).cast(),
                        4,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                let epi = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU_BIAS.0;
                assert_eq!(
                    cublasLtMatmulDescSetAttribute(
                        desc,
                        cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                        (&epi as *const u32).cast(),
                        4,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(
                    cublasLtMatmulDescSetAttribute(
                        desc,
                        cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                        (&dbias as *const u64).cast(),
                        8,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                let b_stride = m as i64;
                assert_eq!(
                    cublasLtMatmulDescSetAttribute(
                        desc,
                        cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,
                        (&b_stride as *const i64).cast(),
                        8,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );

                let order = if is_row {
                    cublasLtOrder_t::CUBLASLT_ORDER_ROW
                } else {
                    cublasLtOrder_t::CUBLASLT_ORDER_COL
                };
                for (lay, r, c_dim, ld_v, str_v) in [
                    (&mut la, a_rows, a_cols, lda, sa),
                    (&mut lb, b_rows, b_cols, ldb, sb),
                    (&mut lc, m, n, ldc, sc),
                    (&mut ld_lay, m, n, ldd, sd),
                ] {
                    assert_eq!(
                        cublasLtMatrixLayoutCreate(
                            lay,
                            cudaDataType_t::CUDA_R_32F,
                            r as u64,
                            c_dim as u64,
                            ld_v as i64
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                    assert_eq!(
                        cublasLtMatrixLayoutSetAttribute(
                            *lay,
                            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_ORDER,
                            (&order.0 as *const i32).cast(),
                            4,
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                    let bc = batch as i32;
                    assert_eq!(
                        cublasLtMatrixLayoutSetAttribute(
                            *lay,
                            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                            (&bc as *const i32).cast(),
                            4,
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                    let sv = str_v as i64;
                    assert_eq!(
                        cublasLtMatrixLayoutSetAttribute(
                            *lay,
                            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                            (&sv as *const i64).cast(),
                            8,
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                }

                let mut heur = cublasLtMatmulHeuristicResult_t::default();
                let mut ret_cnt = 0;
                assert_eq!(
                    cublasLtMatmulAlgoGetHeuristic(
                        lt,
                        desc,
                        la,
                        lb,
                        lc,
                        ld_lay,
                        pref,
                        1,
                        &mut heur,
                        &mut ret_cnt,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(ret_cnt, 1);

                assert_eq!(
                    cublasLtMatmul(
                        lt,
                        desc,
                        (&alpha as *const f32).cast(),
                        da as *const c_void,
                        la,
                        db as *const c_void,
                        lb,
                        (&beta as *const f32).cast(),
                        dc as *const c_void,
                        lc,
                        dd as *mut c_void,
                        ld_lay,
                        &heur.algo,
                        ptr::null_mut(),
                        0,
                        custom_stream.cast(),
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(cuStreamSynchronize(custom_stream), CUresult::CUDA_SUCCESS);

                let mut got = vec![0.0f32; exp.len()];
                assert_eq!(
                    cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), dd, got.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                for b in 0..batch {
                    for row in 0..m {
                        for col in 0..n {
                            let idx = if !is_row {
                                b * sd + row + col * ldd
                            } else {
                                b * sd + row * ldd + col
                            };
                            let diff = (f64::from(got[idx]) - f64::from(exp[idx])).abs();
                            assert!(
                                diff < 1e-4,
                                "cublasLtMatmul is_row={is_row} b={b} ({row},{col}): got={} exp={} diff={diff}",
                                got[idx],
                                exp[idx]
                            );
                        }
                    }
                }

                for lay in [ld_lay, lc, lb, la] {
                    assert_eq!(
                        cublasLtMatrixLayoutDestroy(lay),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                }
                assert_eq!(
                    cublasLtMatmulDescDestroy(desc),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                for p in [dbias, dd, dc, db, da] {
                    assert_eq!(cuMemFree_v2(p), CUresult::CUDA_SUCCESS);
                }
            }
        }

        // 4. FP16 input/output Matmul with Cdesc == NULL, beta == 0, F32 compute & F16 bias + ReLU
        unsafe {
            let (m16, n16, k16) = (17usize, 23usize, 19usize);
            let ha_f = lcg_f32(0x7777_0001, m16 * k16, 64.0);
            let hb_f = lcg_f32(0x8888_0002, k16 * n16, 64.0);
            let hbias_f = lcg_f32(0x9999_0003, m16, 16.0);
            let ha16: Vec<u16> = ha_f.iter().map(|&x| f32_to_f16_bits(x)).collect();
            let hb16: Vec<u16> = hb_f.iter().map(|&x| f32_to_f16_bits(x)).collect();
            let hbias16: Vec<u16> = hbias_f.iter().map(|&x| f32_to_f16_bits(x)).collect();

            let (mut da, mut db, mut dd, mut dbias) = (0u64, 0u64, 0u64, 0u64);
            assert_eq!(
                cuMemAlloc_v2(&mut da, ha16.len() * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut db, hb16.len() * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut dd, m16 * n16 * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut dbias, hbias16.len() * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(da, ha16.as_ptr().cast(), ha16.len() * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(db, hb16.as_ptr().cast(), hb16.len() * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(dbias, hbias16.as_ptr().cast(), hbias16.len() * 2),
                CUresult::CUDA_SUCCESS
            );

            let (mut desc, mut la, mut lb, mut ld_lay) = (
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            assert_eq!(
                cublasLtMatmulDescCreate(
                    &mut desc,
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cudaDataType_t::CUDA_R_32F
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let epi = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU_BIAS.0;
            assert_eq!(
                cublasLtMatmulDescSetAttribute(
                    desc,
                    cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    (&epi as *const u32).cast(),
                    4,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatmulDescSetAttribute(
                    desc,
                    cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    (&dbias as *const u64).cast(),
                    8,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let bias_dt = cudaDataType_t::CUDA_R_16F.0;
            assert_eq!(
                cublasLtMatmulDescSetAttribute(
                    desc,
                    cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                    (&bias_dt as *const i32).cast(),
                    4,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutCreate(
                    &mut la,
                    cudaDataType_t::CUDA_R_16F,
                    m16 as u64,
                    k16 as u64,
                    m16 as i64
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutCreate(
                    &mut lb,
                    cudaDataType_t::CUDA_R_16F,
                    k16 as u64,
                    n16 as u64,
                    k16 as i64
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutCreate(
                    &mut ld_lay,
                    cudaDataType_t::CUDA_R_16F,
                    m16 as u64,
                    n16 as u64,
                    m16 as i64
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );

            let (a_one, b_zero) = (1.0f32, 0.0f32);
            assert_eq!(
                cublasLtMatmul(
                    lt,
                    desc,
                    (&a_one as *const f32).cast(),
                    da as *const c_void,
                    la,
                    db as *const c_void,
                    lb,
                    (&b_zero as *const f32).cast(),
                    ptr::null(),
                    ptr::null_mut(),
                    dd as *mut c_void,
                    ld_lay,
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

            let mut got16 = vec![0u16; m16 * n16];
            assert_eq!(
                cuMemcpyDtoH_v2(got16.as_mut_ptr().cast(), dd, got16.len() * 2),
                CUresult::CUDA_SUCCESS
            );
            for col in 0..n16 {
                for row in 0..m16 {
                    let mut acc = 0.0f32;
                    for p in 0..k16 {
                        acc += f16_bits_to_f32(ha16[row + p * m16])
                            * f16_bits_to_f32(hb16[p + col * k16]);
                    }
                    let out = (acc + f16_bits_to_f32(hbias16[row])).max(0.0);
                    let got = f16_bits_to_f32(got16[row + col * m16]);
                    assert!(
                        (got - out).abs() < 2e-2,
                        "FP16 Matmul+BIAS+RELU mismatch ({row},{col}): got={got} exp={out}"
                    );
                }
            }

            for lay in [ld_lay, lb, la] {
                assert_eq!(
                    cublasLtMatrixLayoutDestroy(lay),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
            }
            assert_eq!(
                cublasLtMatmulDescDestroy(desc),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            for p in [dbias, dd, db, da] {
                assert_eq!(cuMemFree_v2(p), CUresult::CUDA_SUCCESS);
            }
        }

        assert_eq!(cuStreamDestroy_v2(custom_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(
            unsafe { cublasLtMatmulPreferenceDestroy(pref) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            unsafe { cublasLtDestroy(lt) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
    }

    #[test]
    fn cublaslt_matmul_fp32_throughput_benchmark_live_rx590() {
        let mut lt: cublasLtHandle_t = ptr::null_mut();
        assert_eq!(
            unsafe { cublasLtCreate(&mut lt) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
        let mut cnt = 0;
        assert_eq!(
            unsafe { cuDeviceGetCount(&mut cnt) },
            CUresult::CUDA_SUCCESS
        );
        assert!(cnt >= 1);

        let (alpha, beta) = (1.0f32, 0.0f32);
        for d in [256usize, 512, 1024, 2048] {
            let ha = lcg_f32(0x1234_5678, d * d, 128.0);
            let hb = lcg_f32(0x8765_4321, d * d, 128.0);
            let (mut da, mut db, mut dd) = (0u64, 0u64, 0u64);
            let (mut desc, mut la, mut lb, mut ld_lay, mut pref) = (
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            unsafe {
                assert_eq!(cuMemAlloc_v2(&mut da, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut db, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut dd, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemcpyHtoD_v2(da, ha.as_ptr().cast(), d * d * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(db, hb.as_ptr().cast(), d * d * 4),
                    CUresult::CUDA_SUCCESS
                );

                assert_eq!(
                    cublasLtMatmulDescCreate(
                        &mut desc,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        cudaDataType_t::CUDA_R_32F
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(
                    cublasLtMatrixLayoutCreate(
                        &mut la,
                        cudaDataType_t::CUDA_R_32F,
                        d as u64,
                        d as u64,
                        d as i64
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(
                    cublasLtMatrixLayoutCreate(
                        &mut lb,
                        cudaDataType_t::CUDA_R_32F,
                        d as u64,
                        d as u64,
                        d as i64
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(
                    cublasLtMatrixLayoutCreate(
                        &mut ld_lay,
                        cudaDataType_t::CUDA_R_32F,
                        d as u64,
                        d as u64,
                        d as i64
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(
                    cublasLtMatmulPreferenceCreate(&mut pref),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );

                let mut heur = cublasLtMatmulHeuristicResult_t::default();
                let mut ret_cnt = 0;
                assert_eq!(
                    cublasLtMatmulAlgoGetHeuristic(
                        lt,
                        desc,
                        la,
                        lb,
                        ld_lay,
                        ld_lay,
                        pref,
                        1,
                        &mut heur,
                        &mut ret_cnt,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(ret_cnt, 1);

                let mut times = [0u64; 5];
                for iter in 0..7usize {
                    assert_eq!(
                        cublasLtMatmul(
                            lt,
                            desc,
                            (&alpha as *const f32).cast(),
                            da as *const c_void,
                            la,
                            db as *const c_void,
                            lb,
                            (&beta as *const f32).cast(),
                            dd as *const c_void,
                            ld_lay,
                            dd as *mut c_void,
                            ld_lay,
                            &heur.algo,
                            ptr::null_mut(),
                            0,
                            ptr::null_mut(),
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
                    if iter >= 2 {
                        times[iter - 2] = current_context_gpu_telemetry()
                            .expect("telemetry")
                            .last_gpu_dispatch_ns;
                    }
                }
                times.sort_unstable();
                let med_ns = times[2];
                let flops = 2.0 * (d as f64) * (d as f64) * (d as f64);
                let gflops = flops / (med_ns as f64);
                println!(
                    "[MED5 RX590] cublasLtMatmul FP32 {d}x{d}x{d} | {:.3} ms | {gflops:.2} GFLOP/s",
                    med_ns as f64 / 1e6
                );

                assert_eq!(
                    cublasLtMatmulPreferenceDestroy(pref),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                for lay in [ld_lay, lb, la] {
                    assert_eq!(
                        cublasLtMatrixLayoutDestroy(lay),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                }
                assert_eq!(
                    cublasLtMatmulDescDestroy(desc),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                for p in [dd, db, da] {
                    assert_eq!(cuMemFree_v2(p), CUresult::CUDA_SUCCESS);
                }
            }
        }

        assert_eq!(
            unsafe { cublasLtDestroy(lt) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
    }
}
