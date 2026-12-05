#![allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]

//! Rust cuDNN 9 C-ABI neural network library (`libcudnn.so.9`) backed by
//! `libcuda.so.1` (`amdrive-cuda`) and `libcublas.so.11` (`amdrive-cublas`)
//! executing PTX + GEMM kernels directly on AMD Polaris (`gfx803`).

pub mod abi;
mod bridge;
mod kernels;

use crate::abi::*;
use crate::bridge::*;
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};

#[derive(Debug)]
struct HandleState {
    stream: CUstream,
    cublas: CublasHandle,
    module: CUmodule,
    fn_f16_to_f32: CUfunction,
    fn_f32_to_f16: CUfunction,
    fn_reorder_4d_f32: CUfunction,
    fn_activation_f32: CUfunction,
    fn_im2col_f32: CUfunction,
    fn_pooling_f32: CUfunction,
    fn_batchnorm_infer_f32: CUfunction,
    fn_softmax_f32: CUfunction,
}

// SAFETY: Accessed exclusively while holding the global `CudnnRegistry` Mutex.
unsafe impl Send for HandleState {}

#[derive(Debug, Clone)]
struct TensorDescState {
    data_type: cudnnDataType_t,
    format: Option<cudnnTensorFormat_t>,
    dims: Vec<c_int>,
    strides: Vec<c_int>,
    initialized: bool,
}

impl Default for TensorDescState {
    fn default() -> Self {
        Self {
            data_type: cudnnDataType_t::CUDNN_DATA_FLOAT,
            format: None,
            dims: Vec::new(),
            strides: Vec::new(),
            initialized: false,
        }
    }
}

#[derive(Debug, Clone)]
struct ActivationDescState {
    mode: cudnnActivationMode_t,
    nan_opt: cudnnNanPropagation_t,
    coef: f64,
    initialized: bool,
}

impl Default for ActivationDescState {
    fn default() -> Self {
        Self {
            mode: cudnnActivationMode_t::CUDNN_ACTIVATION_RELU,
            nan_opt: cudnnNanPropagation_t::CUDNN_NOT_PROPAGATE_NAN,
            coef: 0.0,
            initialized: false,
        }
    }
}

#[derive(Debug, Clone)]
struct FilterDescState {
    data_type: cudnnDataType_t,
    format: cudnnTensorFormat_t,
    dims: Vec<c_int>,
    initialized: bool,
}

impl Default for FilterDescState {
    fn default() -> Self {
        Self {
            data_type: cudnnDataType_t::CUDNN_DATA_FLOAT,
            format: cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
            dims: Vec::new(),
            initialized: false,
        }
    }
}

#[derive(Debug, Clone)]
struct ConvolutionDescState {
    pad_h: c_int,
    pad_w: c_int,
    stride_h: c_int,
    stride_w: c_int,
    dilation_h: c_int,
    dilation_w: c_int,
    mode: cudnnConvolutionMode_t,
    compute_type: cudnnDataType_t,
    group_count: c_int,
    math_type: cudnnMathType_t,
    initialized: bool,
}

impl Default for ConvolutionDescState {
    fn default() -> Self {
        Self {
            pad_h: 0,
            pad_w: 0,
            stride_h: 1,
            stride_w: 1,
            dilation_h: 1,
            dilation_w: 1,
            mode: cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION,
            compute_type: cudnnDataType_t::CUDNN_DATA_FLOAT,
            group_count: 1,
            math_type: cudnnMathType_t::CUDNN_DEFAULT_MATH,
            initialized: false,
        }
    }
}

#[derive(Debug, Clone)]
struct PoolingDescState {
    mode: cudnnPoolingMode_t,
    nan_opt: cudnnNanPropagation_t,
    window_h: c_int,
    window_w: c_int,
    pad_h: c_int,
    pad_w: c_int,
    stride_h: c_int,
    stride_w: c_int,
    initialized: bool,
}

impl Default for PoolingDescState {
    fn default() -> Self {
        Self {
            mode: cudnnPoolingMode_t::CUDNN_POOLING_MAX,
            nan_opt: cudnnNanPropagation_t::CUDNN_NOT_PROPAGATE_NAN,
            window_h: 1,
            window_w: 1,
            pad_h: 0,
            pad_w: 0,
            stride_h: 1,
            stride_w: 1,
            initialized: false,
        }
    }
}

#[derive(Default)]
struct CudnnRegistry {
    handles: BTreeMap<usize, HandleState>,
    tensors: BTreeMap<usize, TensorDescState>,
    activations: BTreeMap<usize, ActivationDescState>,
    filters: BTreeMap<usize, FilterDescState>,
    convs: BTreeMap<usize, ConvolutionDescState>,
    pools: BTreeMap<usize, PoolingDescState>,
}

static REGISTRY: OnceLock<Mutex<CudnnRegistry>> = OnceLock::new();

fn registry() -> &'static Mutex<CudnnRegistry> {
    REGISTRY.get_or_init(|| Mutex::new(CudnnRegistry::default()))
}

fn ensure_cuda_context() -> Result<(), cudnnStatus_t> {
    let mut ctx: CUcontext = ptr::null_mut();
    // SAFETY: `ctx` is writable stack storage.
    if unsafe { cu_ctx_get_current(&mut ctx) } == CUDA_SUCCESS && !ctx.is_null() {
        return Ok(());
    }
    // SAFETY: `cuInit(0)` is safe and idempotent.
    if unsafe { cu_init(0) } != CUDA_SUCCESS {
        return Err(cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED);
    }
    let mut dev: CUdevice = 0;
    // SAFETY: `dev` is writable stack storage.
    if unsafe { cu_device_get(&mut dev, 0) } != CUDA_SUCCESS {
        return Err(cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED);
    }
    // SAFETY: `ctx` is writable stack storage.
    if unsafe { cu_device_primary_ctx_retain(&mut ctx, dev) } != CUDA_SUCCESS || ctx.is_null() {
        return Err(cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED);
    }
    // SAFETY: `ctx` was retained from primary context.
    if unsafe { cu_ctx_set_current(ctx) } != CUDA_SUCCESS {
        return Err(cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED);
    }
    Ok(())
}

fn is_supported_dtype(dt: cudnnDataType_t) -> bool {
    matches!(
        dt,
        cudnnDataType_t::CUDNN_DATA_FLOAT | cudnnDataType_t::CUDNN_DATA_HALF
    )
}

fn is_packed_nchw(dims: &[c_int], strides: &[c_int]) -> bool {
    if dims.len() != 4 || strides.len() != 4 {
        return false;
    }
    let (n, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
    if n <= 0 || c <= 0 || h <= 0 || w <= 0 {
        return false;
    }
    strides[3] == 1 && strides[2] == w && strides[1] == h * w && strides[0] == c * h * w
}

fn is_packed_nhwc(dims: &[c_int], strides: &[c_int]) -> bool {
    if dims.len() != 4 || strides.len() != 4 {
        return false;
    }
    let (n, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
    if n <= 0 || c <= 0 || h <= 0 || w <= 0 {
        return false;
    }
    strides[1] == 1 && strides[3] == c && strides[2] == w * c && strides[0] == h * w * c
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout4d {
    Nchw,
    Nhwc,
}

fn classify_4d_tensor(t: &TensorDescState) -> Result<([usize; 4], Layout4d), cudnnStatus_t> {
    if !t.initialized {
        return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM);
    }
    if !is_supported_dtype(t.data_type) {
        return Err(cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE);
    }
    if t.dims.len() != 4 || t.strides.len() != 4 {
        return Err(cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_SHAPE);
    }
    for &d in &t.dims {
        if d <= 0 {
            return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM);
        }
    }
    let shape = [
        t.dims[0] as usize,
        t.dims[1] as usize,
        t.dims[2] as usize,
        t.dims[3] as usize,
    ];
    if is_packed_nchw(&t.dims, &t.strides) {
        Ok((shape, Layout4d::Nchw))
    } else if is_packed_nhwc(&t.dims, &t.strides) {
        Ok((shape, Layout4d::Nhwc))
    } else {
        Err(cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_LAYOUT)
    }
}

fn classify_contiguous_tensor(t: &TensorDescState) -> Result<usize, cudnnStatus_t> {
    if !t.initialized {
        return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM);
    }
    if !is_supported_dtype(t.data_type) {
        return Err(cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE);
    }
    if t.dims.is_empty() || t.dims.len() != t.strides.len() {
        return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM);
    }
    let mut total: usize = 1;
    for &d in &t.dims {
        if d <= 0 {
            return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM);
        }
        total = total
            .checked_mul(d as usize)
            .ok_or(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    }
    if is_packed_nchw(&t.dims, &t.strides) || is_packed_nhwc(&t.dims, &t.strides) {
        return Ok(total);
    }
    // Generic contiguous packed check (descending row-major strides).
    let mut expected: c_int = 1;
    for i in (0..t.dims.len()).rev() {
        if t.strides[i] != expected {
            return Err(cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_LAYOUT);
        }
        expected = expected
            .checked_mul(t.dims[i])
            .ok_or(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    }
    Ok(total)
}

unsafe fn read_alpha_beta(
    alpha: *const c_void,
    beta: *const c_void,
) -> Result<(f32, f32), cudnnStatus_t> {
    if alpha.is_null() || beta.is_null() {
        return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER);
    }
    // Per cuDNN spec, scaling factors `alpha` and `beta` are `float` for FP32 and FP16 tensors.
    // SAFETY: Caller passes valid readable `f32` host pointers.
    Ok(unsafe { (*alpha.cast::<f32>(), *beta.cast::<f32>()) })
}

struct GpuBuf {
    ptr: CUdeviceptr,
}

impl GpuBuf {
    fn alloc(bytes: usize) -> Result<Self, cudnnStatus_t> {
        let mut ptr: CUdeviceptr = 0;
        let alloc_bytes = bytes.max(4);
        // SAFETY: `ptr` is writable stack storage.
        if unsafe { cu_mem_alloc(&mut ptr, alloc_bytes) } != CUDA_SUCCESS || ptr == 0 {
            return Err(cudnnStatus_t::CUDNN_STATUS_ALLOC_FAILED);
        }
        Ok(Self { ptr })
    }
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: `self.ptr` was allocated via `cu_mem_alloc`.
            let _ = unsafe { cu_mem_free(self.ptr) };
        }
    }
}

fn launch_1d(
    func: CUfunction,
    stream: CUstream,
    n: u32,
    params: &mut [*mut c_void],
) -> Result<(), cudnnStatus_t> {
    if n == 0 {
        return Ok(());
    }
    let grid_x = n.div_ceil(64);
    // SAFETY: Caller supplies kernel arguments matching `func` signature.
    let rc = unsafe {
        cu_launch_kernel(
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
    if rc != CUDA_SUCCESS {
        return Err(cudnnStatus_t::CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER);
    }
    Ok(())
}

fn convert_f16_to_f32_gpu(
    h: &HandleState,
    src_f16: CUdeviceptr,
    dst_f32: CUdeviceptr,
    n: usize,
) -> Result<(), cudnnStatus_t> {
    let mut s = src_f16;
    let mut d = dst_f32;
    let mut n_u32 = u32::try_from(n).map_err(|_| cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    let mut params: [*mut c_void; 3] = [
        (&mut s as *mut CUdeviceptr).cast(),
        (&mut d as *mut CUdeviceptr).cast(),
        (&mut n_u32 as *mut u32).cast(),
    ];
    launch_1d(h.fn_f16_to_f32, h.stream, n_u32, &mut params)
}

fn convert_f32_to_f16_gpu(
    h: &HandleState,
    src_f32: CUdeviceptr,
    dst_f16: CUdeviceptr,
    n: usize,
) -> Result<(), cudnnStatus_t> {
    let mut s = src_f32;
    let mut d = dst_f16;
    let mut n_u32 = u32::try_from(n).map_err(|_| cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    let mut params: [*mut c_void; 3] = [
        (&mut s as *mut CUdeviceptr).cast(),
        (&mut d as *mut CUdeviceptr).cast(),
        (&mut n_u32 as *mut u32).cast(),
    ];
    launch_1d(h.fn_f32_to_f16, h.stream, n_u32, &mut params)
}

fn reorder_4d_f32_gpu(
    h: &HandleState,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    shape: [usize; 4],
    to_nchw: bool,
) -> Result<(), cudnnStatus_t> {
    let mut s = src;
    let mut d = dst;
    let mut n = u32::try_from(shape[0]).map_err(|_| cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    let mut c = u32::try_from(shape[1]).map_err(|_| cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    let mut hh = u32::try_from(shape[2]).map_err(|_| cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    let mut w = u32::try_from(shape[3]).map_err(|_| cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    let mut dir: u32 = if to_nchw { 1 } else { 0 };
    let total = n
        .checked_mul(c)
        .and_then(|v| v.checked_mul(hh))
        .and_then(|v| v.checked_mul(w))
        .ok_or(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    let mut params: [*mut c_void; 7] = [
        (&mut s as *mut CUdeviceptr).cast(),
        (&mut d as *mut CUdeviceptr).cast(),
        (&mut n as *mut u32).cast(),
        (&mut c as *mut u32).cast(),
        (&mut hh as *mut u32).cast(),
        (&mut w as *mut u32).cast(),
        (&mut dir as *mut u32).cast(),
    ];
    launch_1d(h.fn_reorder_4d_f32, h.stream, total, &mut params)
}

struct PreparedInput4d {
    ptr_f32_nchw: CUdeviceptr,
    _scratch: Vec<GpuBuf>,
}

fn prepare_4d_input_nchw_f32(
    h: &HandleState,
    raw_ptr: CUdeviceptr,
    dt: cudnnDataType_t,
    shape: [usize; 4],
    layout: Layout4d,
) -> Result<PreparedInput4d, cudnnStatus_t> {
    let total = shape[0] * shape[1] * shape[2] * shape[3];
    let mut scratch = Vec::new();
    let f32_ptr = if dt == cudnnDataType_t::CUDNN_DATA_HALF {
        let buf = GpuBuf::alloc(total * 4)?;
        let p = buf.ptr;
        convert_f16_to_f32_gpu(h, raw_ptr, p, total)?;
        scratch.push(buf);
        p
    } else {
        raw_ptr
    };
    let nchw_ptr = if layout == Layout4d::Nhwc {
        let buf = GpuBuf::alloc(total * 4)?;
        let p = buf.ptr;
        reorder_4d_f32_gpu(h, f32_ptr, p, shape, true)?;
        scratch.push(buf);
        p
    } else {
        f32_ptr
    };
    Ok(PreparedInput4d {
        ptr_f32_nchw: nchw_ptr,
        _scratch: scratch,
    })
}

struct StagedOutput4d {
    work_ptr_f32_nchw: CUdeviceptr,
    dest_raw_ptr: CUdeviceptr,
    dest_dt: cudnnDataType_t,
    shape: [usize; 4],
    dest_layout: Layout4d,
    needs_load_existing: bool,
    scratch: Vec<GpuBuf>,
}

fn stage_4d_output_nchw_f32(
    h: &HandleState,
    raw_ptr: CUdeviceptr,
    dt: cudnnDataType_t,
    shape: [usize; 4],
    layout: Layout4d,
    beta: f32,
) -> Result<StagedOutput4d, cudnnStatus_t> {
    let total = shape[0] * shape[1] * shape[2] * shape[3];
    let needs_load_existing = beta != 0.0;
    let mut scratch = Vec::new();
    let direct_f32_nchw = dt == cudnnDataType_t::CUDNN_DATA_FLOAT && layout == Layout4d::Nchw;
    let work_ptr = if direct_f32_nchw {
        raw_ptr
    } else {
        let buf = GpuBuf::alloc(total * 4)?;
        let p = buf.ptr;
        if needs_load_existing {
            if layout == Layout4d::Nhwc {
                let src_f32 = if dt == cudnnDataType_t::CUDNN_DATA_HALF {
                    let tmp = GpuBuf::alloc(total * 4)?;
                    let tp = tmp.ptr;
                    convert_f16_to_f32_gpu(h, raw_ptr, tp, total)?;
                    scratch.push(tmp);
                    tp
                } else {
                    raw_ptr
                };
                reorder_4d_f32_gpu(h, src_f32, p, shape, true)?;
            } else if dt == cudnnDataType_t::CUDNN_DATA_HALF {
                convert_f16_to_f32_gpu(h, raw_ptr, p, total)?;
            }
        }
        scratch.push(buf);
        p
    };
    Ok(StagedOutput4d {
        work_ptr_f32_nchw: work_ptr,
        dest_raw_ptr: raw_ptr,
        dest_dt: dt,
        shape,
        dest_layout: layout,
        needs_load_existing,
        scratch,
    })
}

fn commit_4d_output_nchw_f32(
    h: &HandleState,
    mut staged: StagedOutput4d,
) -> Result<(), cudnnStatus_t> {
    let _ = staged.needs_load_existing;
    let total = staged.shape[0] * staged.shape[1] * staged.shape[2] * staged.shape[3];
    let direct_f32_nchw =
        staged.dest_dt == cudnnDataType_t::CUDNN_DATA_FLOAT && staged.dest_layout == Layout4d::Nchw;
    if direct_f32_nchw {
        return Ok(());
    }
    let f32_final = if staged.dest_layout == Layout4d::Nhwc {
        if staged.dest_dt == cudnnDataType_t::CUDNN_DATA_FLOAT {
            reorder_4d_f32_gpu(
                h,
                staged.work_ptr_f32_nchw,
                staged.dest_raw_ptr,
                staged.shape,
                false,
            )?;
            return Ok(());
        }
        let buf = GpuBuf::alloc(total * 4)?;
        let p = buf.ptr;
        reorder_4d_f32_gpu(h, staged.work_ptr_f32_nchw, p, staged.shape, false)?;
        staged.scratch.push(buf);
        p
    } else {
        staged.work_ptr_f32_nchw
    };
    if staged.dest_dt == cudnnDataType_t::CUDNN_DATA_HALF {
        convert_f32_to_f16_gpu(h, f32_final, staged.dest_raw_ptr, total)?;
    }
    Ok(())
}

// ============================================================================
// Version, Error String & Handle Management
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn cudnnGetVersion() -> usize {
    CUDNN_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn cudnnGetCudartVersion() -> usize {
    AMDRIVE_CUDART_VERSION_FOR_CUDNN
}

#[unsafe(no_mangle)]
pub extern "C" fn cudnnGetErrorString(status: cudnnStatus_t) -> *const c_char {
    let s: &'static CStr = match status {
        cudnnStatus_t::CUDNN_STATUS_SUCCESS => c"CUDNN_STATUS_SUCCESS",
        cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED => c"CUDNN_STATUS_NOT_INITIALIZED",
        cudnnStatus_t::CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH => {
            c"CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH"
        }
        cudnnStatus_t::CUDNN_STATUS_BAD_PARAM => c"CUDNN_STATUS_BAD_PARAM",
        cudnnStatus_t::CUDNN_STATUS_INVALID_VALUE => c"CUDNN_STATUS_INVALID_VALUE",
        cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER => {
            c"CUDNN_STATUS_BAD_PARAM_NULL_POINTER"
        }
        cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH => {
            c"CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH"
        }
        cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED => c"CUDNN_STATUS_NOT_SUPPORTED",
        cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_SHAPE => c"CUDNN_STATUS_NOT_SUPPORTED_SHAPE",
        cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE => {
            c"CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE"
        }
        cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_LAYOUT => c"CUDNN_STATUS_NOT_SUPPORTED_LAYOUT",
        cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR => c"CUDNN_STATUS_INTERNAL_ERROR",
        cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED => {
            c"CUDNN_STATUS_ALLOC_FAILED"
        }
        cudnnStatus_t::CUDNN_STATUS_EXECUTION_FAILED => c"CUDNN_STATUS_EXECUTION_FAILED",
        cudnnStatus_t::CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER => {
            c"CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER"
        }
        cudnnStatus_t::CUDNN_STATUS_EXECUTION_FAILED_CUBLAS => {
            c"CUDNN_STATUS_EXECUTION_FAILED_CUBLAS"
        }
        _ => c"CUDNN_STATUS_UNKNOWN",
    };
    s.as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnCreate(handle: *mut cudnnHandle_t) -> cudnnStatus_t {
    if handle.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if let Err(e) = ensure_cuda_context() {
        return e;
    }

    let mut cublas: CublasHandle = ptr::null_mut();
    // SAFETY: `cublas` is writable stack storage.
    if unsafe { cublas_create(&mut cublas) } != CUBLAS_STATUS_SUCCESS || cublas.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    }

    let mut module: CUmodule = ptr::null_mut();
    // SAFETY: `cudnn_kernels_ptx` returns a static NUL-terminated PTX 7.0 module.
    if unsafe { cu_module_load_data(&mut module, kernels::cudnn_kernels_ptx().as_ptr().cast()) }
        != CUDA_SUCCESS
        || module.is_null()
    {
        // SAFETY: Roll back cuBLAS handle on PTX module load failure.
        let _ = unsafe { cublas_destroy(cublas) };
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    }

    let mut fn_f16_to_f32: CUfunction = ptr::null_mut();
    let mut fn_f32_to_f16: CUfunction = ptr::null_mut();
    let mut fn_reorder_4d_f32: CUfunction = ptr::null_mut();
    let mut fn_activation_f32: CUfunction = ptr::null_mut();
    let mut fn_im2col_f32: CUfunction = ptr::null_mut();
    let mut fn_pooling_f32: CUfunction = ptr::null_mut();
    let mut fn_batchnorm_infer_f32: CUfunction = ptr::null_mut();
    let mut fn_softmax_f32: CUfunction = ptr::null_mut();

    // SAFETY: `module` is valid and all kernel names are static C strings.
    let load_ok = unsafe {
        cu_module_get_function(
            &mut fn_f16_to_f32,
            module,
            c"amdrive_cudnn_f16_to_f32".as_ptr(),
        ) == CUDA_SUCCESS
            && cu_module_get_function(
                &mut fn_f32_to_f16,
                module,
                c"amdrive_cudnn_f32_to_f16".as_ptr(),
            ) == CUDA_SUCCESS
            && cu_module_get_function(
                &mut fn_reorder_4d_f32,
                module,
                c"amdrive_cudnn_reorder_4d_f32".as_ptr(),
            ) == CUDA_SUCCESS
            && cu_module_get_function(
                &mut fn_activation_f32,
                module,
                c"amdrive_cudnn_activation_f32".as_ptr(),
            ) == CUDA_SUCCESS
            && cu_module_get_function(
                &mut fn_im2col_f32,
                module,
                c"amdrive_cudnn_im2col_f32".as_ptr(),
            ) == CUDA_SUCCESS
            && cu_module_get_function(
                &mut fn_pooling_f32,
                module,
                c"amdrive_cudnn_pooling_f32".as_ptr(),
            ) == CUDA_SUCCESS
            && cu_module_get_function(
                &mut fn_batchnorm_infer_f32,
                module,
                c"amdrive_cudnn_batchnorm_infer_f32".as_ptr(),
            ) == CUDA_SUCCESS
            && cu_module_get_function(
                &mut fn_softmax_f32,
                module,
                c"amdrive_cudnn_softmax_f32".as_ptr(),
            ) == CUDA_SUCCESS
    };

    if !load_ok {
        // SAFETY: Roll back resources on missing kernel function.
        unsafe {
            let _ = cu_module_unload(module);
            let _ = cublas_destroy(cublas);
        }
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    }

    let raw_handle = Box::into_raw(Box::new([0u8; 8])) as cudnnHandle_t;
    let Ok(mut reg) = registry().lock() else {
        // SAFETY: Reclaim box and roll back GPU resources on mutex poison.
        unsafe {
            drop(Box::from_raw(raw_handle.cast::<[u8; 8]>()));
            let _ = cu_module_unload(module);
            let _ = cublas_destroy(cublas);
        }
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    reg.handles.insert(
        raw_handle as usize,
        HandleState {
            stream: ptr::null_mut(),
            cublas,
            module,
            fn_f16_to_f32,
            fn_f32_to_f16,
            fn_reorder_4d_f32,
            fn_activation_f32,
            fn_im2col_f32,
            fn_pooling_f32,
            fn_batchnorm_infer_f32,
            fn_softmax_f32,
        },
    );
    // SAFETY: `handle` is checked non-null.
    unsafe { *handle = raw_handle };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnDestroy(handle: cudnnHandle_t) -> cudnnStatus_t {
    if handle.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let state = {
        let Ok(mut reg) = registry().lock() else {
            return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
        };
        reg.handles.remove(&(handle as usize))
    };
    let Some(st) = state else {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    };
    // SAFETY: `handle` came from `cudnnCreate`; unload module and destroy cuBLAS handle.
    unsafe {
        drop(Box::from_raw(handle.cast::<[u8; 8]>()));
        let _ = cu_module_unload(st.module);
        let _ = cublas_destroy(st.cublas);
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnSetStream(
    handle: cudnnHandle_t,
    streamId: cudaStream_t,
) -> cudnnStatus_t {
    if handle.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.handles.get_mut(&(handle as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    };
    // SAFETY: `st.cublas` is a valid cuBLAS handle owned by `HandleState`.
    if unsafe { cublas_set_stream(st.cublas, streamId) } != CUBLAS_STATUS_SUCCESS {
        return cudnnStatus_t::CUDNN_STATUS_EXECUTION_FAILED_CUBLAS;
    }
    st.stream = streamId;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnGetStream(
    handle: cudnnHandle_t,
    streamId: *mut cudaStream_t,
) -> cudnnStatus_t {
    if handle.is_null() || streamId.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.handles.get(&(handle as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    };
    // SAFETY: `streamId` is checked non-null.
    unsafe { *streamId = st.stream };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

// ============================================================================
// Tensor Descriptors
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnCreateTensorDescriptor(
    tensorDesc: *mut cudnnTensorDescriptor_t,
) -> cudnnStatus_t {
    if tensorDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let raw = Box::into_raw(Box::new([0u8; 8])) as cudnnTensorDescriptor_t;
    let Ok(mut reg) = registry().lock() else {
        // SAFETY: `raw` was just allocated.
        unsafe { drop(Box::from_raw(raw.cast::<[u8; 8]>())) };
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    reg.tensors.insert(raw as usize, TensorDescState::default());
    // SAFETY: `tensorDesc` is checked non-null.
    unsafe { *tensorDesc = raw };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnDestroyTensorDescriptor(
    tensorDesc: cudnnTensorDescriptor_t,
) -> cudnnStatus_t {
    if tensorDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let removed = {
        let Ok(mut reg) = registry().lock() else {
            return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
        };
        reg.tensors.remove(&(tensorDesc as usize))
    };
    if removed.is_none() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    // SAFETY: `tensorDesc` was allocated by `cudnnCreateTensorDescriptor`.
    unsafe { drop(Box::from_raw(tensorDesc.cast::<[u8; 8]>())) };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cudnnSetTensor4dDescriptor(
    tensorDesc: cudnnTensorDescriptor_t,
    format: cudnnTensorFormat_t,
    dataType: cudnnDataType_t,
    n: c_int,
    c: c_int,
    h: c_int,
    w: c_int,
) -> cudnnStatus_t {
    if tensorDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if n <= 0 || c <= 0 || h <= 0 || w <= 0 {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if !is_supported_dtype(dataType) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    let strides = match format {
        cudnnTensorFormat_t::CUDNN_TENSOR_NCHW => {
            let Some(hw) = h.checked_mul(w) else {
                return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
            };
            let Some(chw) = c.checked_mul(hw) else {
                return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
            };
            vec![chw, hw, w, 1]
        }
        cudnnTensorFormat_t::CUDNN_TENSOR_NHWC => {
            let Some(wc) = w.checked_mul(c) else {
                return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
            };
            let Some(hwc) = h.checked_mul(wc) else {
                return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
            };
            vec![hwc, 1, wc, c]
        }
        _ => return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_LAYOUT,
    };
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.tensors.get_mut(&(tensorDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    st.data_type = dataType;
    st.format = Some(format);
    st.dims = vec![n, c, h, w];
    st.strides = strides;
    st.initialized = true;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cudnnSetTensor4dDescriptorEx(
    tensorDesc: cudnnTensorDescriptor_t,
    dataType: cudnnDataType_t,
    n: c_int,
    c: c_int,
    h: c_int,
    w: c_int,
    nStride: c_int,
    cStride: c_int,
    hStride: c_int,
    wStride: c_int,
) -> cudnnStatus_t {
    if tensorDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if n <= 0 || c <= 0 || h <= 0 || w <= 0 {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if nStride <= 0 || cStride <= 0 || hStride <= 0 || wStride <= 0 {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if !is_supported_dtype(dataType) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    let dims = vec![n, c, h, w];
    let strides = vec![nStride, cStride, hStride, wStride];
    let format = if is_packed_nchw(&dims, &strides) {
        Some(cudnnTensorFormat_t::CUDNN_TENSOR_NCHW)
    } else if is_packed_nhwc(&dims, &strides) {
        Some(cudnnTensorFormat_t::CUDNN_TENSOR_NHWC)
    } else {
        None
    };
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.tensors.get_mut(&(tensorDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    st.data_type = dataType;
    st.format = format;
    st.dims = dims;
    st.strides = strides;
    st.initialized = true;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnGetTensor4dDescriptor(
    tensorDesc: cudnnTensorDescriptor_t,
    dataType: *mut cudnnDataType_t,
    n: *mut c_int,
    c: *mut c_int,
    h: *mut c_int,
    w: *mut c_int,
    nStride: *mut c_int,
    cStride: *mut c_int,
    hStride: *mut c_int,
    wStride: *mut c_int,
) -> cudnnStatus_t {
    if tensorDesc.is_null()
        || dataType.is_null()
        || n.is_null()
        || c.is_null()
        || h.is_null()
        || w.is_null()
        || nStride.is_null()
        || cStride.is_null()
        || hStride.is_null()
        || wStride.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.tensors.get(&(tensorDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    if !st.initialized || st.dims.len() != 4 || st.strides.len() != 4 {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    // SAFETY: All output pointers were verified non-null.
    unsafe {
        *dataType = st.data_type;
        *n = st.dims[0];
        *c = st.dims[1];
        *h = st.dims[2];
        *w = st.dims[3];
        *nStride = st.strides[0];
        *cStride = st.strides[1];
        *hStride = st.strides[2];
        *wStride = st.strides[3];
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnSetTensorNdDescriptor(
    tensorDesc: cudnnTensorDescriptor_t,
    dataType: cudnnDataType_t,
    nbDims: c_int,
    dimA: *const c_int,
    strideA: *const c_int,
) -> cudnnStatus_t {
    if tensorDesc.is_null() || dimA.is_null() || strideA.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if nbDims < 1 || nbDims as usize > CUDNN_DIM_MAX {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if !is_supported_dtype(dataType) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    let nd = nbDims as usize;
    // SAFETY: Caller passes arrays of length `nbDims`.
    let dims = unsafe { std::slice::from_raw_parts(dimA, nd) }.to_vec();
    // SAFETY: Caller passes arrays of length `nbDims`.
    let strides = unsafe { std::slice::from_raw_parts(strideA, nd) }.to_vec();
    for i in 0..nd {
        if dims[i] <= 0 || strides[i] <= 0 {
            return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
        }
    }
    let format = if nd == 4 && is_packed_nchw(&dims, &strides) {
        Some(cudnnTensorFormat_t::CUDNN_TENSOR_NCHW)
    } else if nd == 4 && is_packed_nhwc(&dims, &strides) {
        Some(cudnnTensorFormat_t::CUDNN_TENSOR_NHWC)
    } else {
        None
    };
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.tensors.get_mut(&(tensorDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    st.data_type = dataType;
    st.format = format;
    st.dims = dims;
    st.strides = strides;
    st.initialized = true;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

// ============================================================================
// Activation Descriptors & Forward
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnCreateActivationDescriptor(
    activationDesc: *mut cudnnActivationDescriptor_t,
) -> cudnnStatus_t {
    if activationDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let raw = Box::into_raw(Box::new([0u8; 8])) as cudnnActivationDescriptor_t;
    let Ok(mut reg) = registry().lock() else {
        // SAFETY: `raw` was just allocated.
        unsafe { drop(Box::from_raw(raw.cast::<[u8; 8]>())) };
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    reg.activations
        .insert(raw as usize, ActivationDescState::default());
    // SAFETY: `activationDesc` is checked non-null.
    unsafe { *activationDesc = raw };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnDestroyActivationDescriptor(
    activationDesc: cudnnActivationDescriptor_t,
) -> cudnnStatus_t {
    if activationDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let removed = {
        let Ok(mut reg) = registry().lock() else {
            return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
        };
        reg.activations.remove(&(activationDesc as usize))
    };
    if removed.is_none() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    // SAFETY: `activationDesc` was allocated by `cudnnCreateActivationDescriptor`.
    unsafe { drop(Box::from_raw(activationDesc.cast::<[u8; 8]>())) };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cudnnSetActivationDescriptor(
    activationDesc: cudnnActivationDescriptor_t,
    mode: cudnnActivationMode_t,
    reluNanOpt: cudnnNanPropagation_t,
    coef: f64,
) -> cudnnStatus_t {
    if activationDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if !matches!(
        mode,
        cudnnActivationMode_t::CUDNN_ACTIVATION_SIGMOID
            | cudnnActivationMode_t::CUDNN_ACTIVATION_RELU
            | cudnnActivationMode_t::CUDNN_ACTIVATION_TANH
            | cudnnActivationMode_t::CUDNN_ACTIVATION_CLIPPED_RELU
            | cudnnActivationMode_t::CUDNN_ACTIVATION_ELU
            | cudnnActivationMode_t::CUDNN_ACTIVATION_IDENTITY
    ) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED;
    }
    if !matches!(
        reluNanOpt,
        cudnnNanPropagation_t::CUDNN_NOT_PROPAGATE_NAN | cudnnNanPropagation_t::CUDNN_PROPAGATE_NAN
    ) {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if mode == cudnnActivationMode_t::CUDNN_ACTIVATION_CLIPPED_RELU && coef < 0.0 {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.activations.get_mut(&(activationDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    st.mode = mode;
    st.nan_opt = reluNanOpt;
    st.coef = coef;
    st.initialized = true;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnGetActivationDescriptor(
    activationDesc: cudnnActivationDescriptor_t,
    mode: *mut cudnnActivationMode_t,
    reluNanOpt: *mut cudnnNanPropagation_t,
    coef: *mut f64,
) -> cudnnStatus_t {
    if activationDesc.is_null() || mode.is_null() || reluNanOpt.is_null() || coef.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.activations.get(&(activationDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    if !st.initialized {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    // SAFETY: All output pointers were checked non-null.
    unsafe {
        *mode = st.mode;
        *reluNanOpt = st.nan_opt;
        *coef = st.coef;
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnActivationForward(
    handle: cudnnHandle_t,
    activationDesc: cudnnActivationDescriptor_t,
    alpha: *const c_void,
    xDesc: cudnnTensorDescriptor_t,
    x: *const c_void,
    beta: *const c_void,
    yDesc: cudnnTensorDescriptor_t,
    y: *mut c_void,
) -> cudnnStatus_t {
    if handle.is_null()
        || activationDesc.is_null()
        || xDesc.is_null()
        || yDesc.is_null()
        || x.is_null()
        || y.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    // SAFETY: `alpha` and `beta` validated inside `read_alpha_beta`.
    let (mut alpha_val, mut beta_val) = match unsafe { read_alpha_beta(alpha, beta) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(h) = reg.handles.get(&(handle as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    };
    let Some(act) = reg.activations.get(&(activationDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(xt) = reg.tensors.get(&(xDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(yt) = reg.tensors.get(&(yDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    if !act.initialized || !xt.initialized || !yt.initialized {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if xt.dims != yt.dims || xt.strides != yt.strides {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    if xt.data_type != yt.data_type {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    let total = match classify_contiguous_tensor(xt) {
        Ok(n) => n,
        Err(e) => return e,
    };
    let mut n_u32 = match u32::try_from(total) {
        Ok(v) => v,
        Err(_) => return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM,
    };

    let mut scratch = Vec::new();
    let x_f32 = if xt.data_type == cudnnDataType_t::CUDNN_DATA_HALF {
        let buf = match GpuBuf::alloc(total * 4) {
            Ok(b) => b,
            Err(e) => return e,
        };
        let p = buf.ptr;
        if let Err(e) = convert_f16_to_f32_gpu(h, x as CUdeviceptr, p, total) {
            return e;
        }
        scratch.push(buf);
        p
    } else {
        x as CUdeviceptr
    };

    let y_f32 = if yt.data_type == cudnnDataType_t::CUDNN_DATA_HALF {
        let buf = match GpuBuf::alloc(total * 4) {
            Ok(b) => b,
            Err(e) => return e,
        };
        let p = buf.ptr;
        if beta_val != 0.0
            && let Err(e) = convert_f16_to_f32_gpu(h, y as CUdeviceptr, p, total)
        {
            return e;
        }
        scratch.push(buf);
        p
    } else {
        y as CUdeviceptr
    };

    let mut xp = x_f32;
    let mut yp = y_f32;
    let mut mode_u32 = act.mode.0;
    let mut coef_f32 = act.coef as f32;
    let mut params: [*mut c_void; 7] = [
        (&mut xp as *mut CUdeviceptr).cast(),
        (&mut yp as *mut CUdeviceptr).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut mode_u32 as *mut u32).cast(),
        (&mut alpha_val as *mut f32).cast(),
        (&mut beta_val as *mut f32).cast(),
        (&mut coef_f32 as *mut f32).cast(),
    ];
    if let Err(e) = launch_1d(h.fn_activation_f32, h.stream, n_u32, &mut params) {
        return e;
    }

    if yt.data_type == cudnnDataType_t::CUDNN_DATA_HALF
        && let Err(e) = convert_f32_to_f16_gpu(h, y_f32, y as CUdeviceptr, total)
    {
        return e;
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

// ============================================================================
// Filter & Convolution Descriptors + Forward Convolution
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnCreateFilterDescriptor(
    filterDesc: *mut cudnnFilterDescriptor_t,
) -> cudnnStatus_t {
    if filterDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let raw = Box::into_raw(Box::new([0u8; 8])) as cudnnFilterDescriptor_t;
    let Ok(mut reg) = registry().lock() else {
        // SAFETY: `raw` was just allocated.
        unsafe { drop(Box::from_raw(raw.cast::<[u8; 8]>())) };
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    reg.filters.insert(raw as usize, FilterDescState::default());
    // SAFETY: `filterDesc` is checked non-null.
    unsafe { *filterDesc = raw };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnDestroyFilterDescriptor(
    filterDesc: cudnnFilterDescriptor_t,
) -> cudnnStatus_t {
    if filterDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let removed = {
        let Ok(mut reg) = registry().lock() else {
            return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
        };
        reg.filters.remove(&(filterDesc as usize))
    };
    if removed.is_none() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    // SAFETY: `filterDesc` was allocated by `cudnnCreateFilterDescriptor`.
    unsafe { drop(Box::from_raw(filterDesc.cast::<[u8; 8]>())) };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cudnnSetFilter4dDescriptor(
    filterDesc: cudnnFilterDescriptor_t,
    dataType: cudnnDataType_t,
    format: cudnnTensorFormat_t,
    k: c_int,
    c: c_int,
    h: c_int,
    w: c_int,
) -> cudnnStatus_t {
    if filterDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if k <= 0 || c <= 0 || h <= 0 || w <= 0 {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if !is_supported_dtype(dataType) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    if !matches!(
        format,
        cudnnTensorFormat_t::CUDNN_TENSOR_NCHW | cudnnTensorFormat_t::CUDNN_TENSOR_NHWC
    ) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
    }
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.filters.get_mut(&(filterDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    st.data_type = dataType;
    st.format = format;
    st.dims = vec![k, c, h, w];
    st.initialized = true;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnGetFilter4dDescriptor(
    filterDesc: cudnnFilterDescriptor_t,
    dataType: *mut cudnnDataType_t,
    format: *mut cudnnTensorFormat_t,
    k: *mut c_int,
    c: *mut c_int,
    h: *mut c_int,
    w: *mut c_int,
) -> cudnnStatus_t {
    if filterDesc.is_null()
        || dataType.is_null()
        || format.is_null()
        || k.is_null()
        || c.is_null()
        || h.is_null()
        || w.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.filters.get(&(filterDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    if !st.initialized || st.dims.len() != 4 {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    // SAFETY: All output pointers were checked non-null.
    unsafe {
        *dataType = st.data_type;
        *format = st.format;
        *k = st.dims[0];
        *c = st.dims[1];
        *h = st.dims[2];
        *w = st.dims[3];
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnSetFilterNdDescriptor(
    filterDesc: cudnnFilterDescriptor_t,
    dataType: cudnnDataType_t,
    format: cudnnTensorFormat_t,
    nbDims: c_int,
    filterDimA: *const c_int,
) -> cudnnStatus_t {
    if filterDesc.is_null() || filterDimA.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if nbDims < 1 || nbDims as usize > CUDNN_DIM_MAX {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if !is_supported_dtype(dataType) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    if !matches!(
        format,
        cudnnTensorFormat_t::CUDNN_TENSOR_NCHW | cudnnTensorFormat_t::CUDNN_TENSOR_NHWC
    ) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
    }
    // SAFETY: `filterDimA` has `nbDims` elements.
    let dims = unsafe { std::slice::from_raw_parts(filterDimA, nbDims as usize) }.to_vec();
    if dims.iter().any(|&d| d <= 0) {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.filters.get_mut(&(filterDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    st.data_type = dataType;
    st.format = format;
    st.dims = dims;
    st.initialized = true;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnCreateConvolutionDescriptor(
    convDesc: *mut cudnnConvolutionDescriptor_t,
) -> cudnnStatus_t {
    if convDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let raw = Box::into_raw(Box::new([0u8; 8])) as cudnnConvolutionDescriptor_t;
    let Ok(mut reg) = registry().lock() else {
        // SAFETY: `raw` was just allocated.
        unsafe { drop(Box::from_raw(raw.cast::<[u8; 8]>())) };
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    reg.convs
        .insert(raw as usize, ConvolutionDescState::default());
    // SAFETY: `convDesc` is checked non-null.
    unsafe { *convDesc = raw };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnDestroyConvolutionDescriptor(
    convDesc: cudnnConvolutionDescriptor_t,
) -> cudnnStatus_t {
    if convDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let removed = {
        let Ok(mut reg) = registry().lock() else {
            return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
        };
        reg.convs.remove(&(convDesc as usize))
    };
    if removed.is_none() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    // SAFETY: `convDesc` was allocated by `cudnnCreateConvolutionDescriptor`.
    unsafe { drop(Box::from_raw(convDesc.cast::<[u8; 8]>())) };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cudnnSetConvolution2dDescriptor(
    convDesc: cudnnConvolutionDescriptor_t,
    pad_h: c_int,
    pad_w: c_int,
    u: c_int,
    v: c_int,
    dilation_h: c_int,
    dilation_w: c_int,
    mode: cudnnConvolutionMode_t,
    computeType: cudnnDataType_t,
) -> cudnnStatus_t {
    if convDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if pad_h < 0 || pad_w < 0 || u <= 0 || v <= 0 || dilation_h <= 0 || dilation_w <= 0 {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if !matches!(
        mode,
        cudnnConvolutionMode_t::CUDNN_CONVOLUTION | cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION
    ) {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if !is_supported_dtype(computeType) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.convs.get_mut(&(convDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    st.pad_h = pad_h;
    st.pad_w = pad_w;
    st.stride_h = u;
    st.stride_w = v;
    st.dilation_h = dilation_h;
    st.dilation_w = dilation_w;
    st.mode = mode;
    st.compute_type = computeType;
    st.initialized = true;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cudnnSetConvolutionGroupCount(
    convDesc: cudnnConvolutionDescriptor_t,
    groupCount: c_int,
) -> cudnnStatus_t {
    if convDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if groupCount <= 0 {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.convs.get_mut(&(convDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    st.group_count = groupCount;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cudnnSetConvolutionMathType(
    convDesc: cudnnConvolutionDescriptor_t,
    mathType: cudnnMathType_t,
) -> cudnnStatus_t {
    if convDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.convs.get_mut(&(convDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    st.math_type = mathType;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

fn compute_conv2d_out_dims(
    in_shape: [usize; 4],
    f: &FilterDescState,
    c: &ConvolutionDescState,
) -> Result<[usize; 4], cudnnStatus_t> {
    if !f.initialized || !c.initialized {
        return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM);
    }
    if f.dims.len() != 4 {
        return Err(cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_SHAPE);
    }
    if c.group_count != 1 {
        return Err(cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED);
    }
    let k_out = f.dims[0] as usize;
    let c_flt = f.dims[1] as usize;
    let r = f.dims[2] as usize;
    let s = f.dims[3] as usize;
    if c_flt != in_shape[1] {
        return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH);
    }
    let eff_r = (r - 1) * (c.dilation_h as usize) + 1;
    let eff_s = (s - 1) * (c.dilation_w as usize) + 1;
    let num_h = (in_shape[2] as isize) + 2 * (c.pad_h as isize) - (eff_r as isize);
    let num_w = (in_shape[3] as isize) + 2 * (c.pad_w as isize) - (eff_s as isize);
    if num_h < 0 || num_w < 0 {
        return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH);
    }
    let h_out = (num_h as usize) / (c.stride_h as usize) + 1;
    let w_out = (num_w as usize) / (c.stride_w as usize) + 1;
    Ok([in_shape[0], k_out, h_out, w_out])
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnGetConvolution2dForwardOutputDim(
    convDesc: cudnnConvolutionDescriptor_t,
    inputTensorDesc: cudnnTensorDescriptor_t,
    filterDesc: cudnnFilterDescriptor_t,
    n: *mut c_int,
    c: *mut c_int,
    h: *mut c_int,
    w: *mut c_int,
) -> cudnnStatus_t {
    if convDesc.is_null()
        || inputTensorDesc.is_null()
        || filterDesc.is_null()
        || n.is_null()
        || c.is_null()
        || h.is_null()
        || w.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(cd) = reg.convs.get(&(convDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(xt) = reg.tensors.get(&(inputTensorDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(fd) = reg.filters.get(&(filterDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let (in_shape, _) = match classify_4d_tensor(xt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let out_shape = match compute_conv2d_out_dims(in_shape, fd, cd) {
        Ok(v) => v,
        Err(e) => return e,
    };
    // SAFETY: Output pointers checked non-null.
    unsafe {
        *n = out_shape[0] as c_int;
        *c = out_shape[1] as c_int;
        *h = out_shape[2] as c_int;
        *w = out_shape[3] as c_int;
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

fn conv2d_gemm_workspace_bytes(
    in_shape: [usize; 4],
    fd: &FilterDescState,
    out_shape: [usize; 4],
) -> Result<usize, cudnnStatus_t> {
    let crs = in_shape[1]
        .checked_mul(fd.dims[2] as usize)
        .and_then(|v| v.checked_mul(fd.dims[3] as usize))
        .ok_or(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    let hw_out = out_shape[2]
        .checked_mul(out_shape[3])
        .ok_or(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)?;
    crs.checked_mul(hw_out)
        .and_then(|v| v.checked_mul(4))
        .ok_or(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnGetConvolutionForwardWorkspaceSize(
    handle: cudnnHandle_t,
    xDesc: cudnnTensorDescriptor_t,
    wDesc: cudnnFilterDescriptor_t,
    convDesc: cudnnConvolutionDescriptor_t,
    yDesc: cudnnTensorDescriptor_t,
    algo: cudnnConvolutionFwdAlgo_t,
    sizeInBytes: *mut usize,
) -> cudnnStatus_t {
    if handle.is_null()
        || xDesc.is_null()
        || wDesc.is_null()
        || convDesc.is_null()
        || yDesc.is_null()
        || sizeInBytes.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    if !reg.handles.contains_key(&(handle as usize)) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    }
    let Some(xt) = reg.tensors.get(&(xDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(fd) = reg.filters.get(&(wDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(cd) = reg.convs.get(&(convDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(yt) = reg.tensors.get(&(yDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let (in_shape, _) = match classify_4d_tensor(xt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_shape, _) = match classify_4d_tensor(yt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let expected_out = match compute_conv2d_out_dims(in_shape, fd, cd) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if out_shape != expected_out {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    if !matches!(
        algo,
        cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM
            | cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM
            | cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_GEMM
    ) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED;
    }
    let ws_bytes = match conv2d_gemm_workspace_bytes(in_shape, fd, out_shape) {
        Ok(v) => v,
        Err(e) => return e,
    };
    // SAFETY: `sizeInBytes` checked non-null.
    unsafe { *sizeInBytes = ws_bytes };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnGetConvolutionForwardAlgorithm_v7(
    handle: cudnnHandle_t,
    srcDesc: cudnnTensorDescriptor_t,
    filterDesc: cudnnFilterDescriptor_t,
    convDesc: cudnnConvolutionDescriptor_t,
    destDesc: cudnnTensorDescriptor_t,
    requestedAlgoCount: c_int,
    returnedAlgoCount: *mut c_int,
    perfResults: *mut cudnnConvolutionFwdAlgoPerf_t,
) -> cudnnStatus_t {
    if handle.is_null()
        || srcDesc.is_null()
        || filterDesc.is_null()
        || convDesc.is_null()
        || destDesc.is_null()
        || returnedAlgoCount.is_null()
        || perfResults.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if requestedAlgoCount <= 0 {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    if !reg.handles.contains_key(&(handle as usize)) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    }
    let Some(xt) = reg.tensors.get(&(srcDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(fd) = reg.filters.get(&(filterDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(cd) = reg.convs.get(&(convDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(yt) = reg.tensors.get(&(destDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let (in_shape, _) = match classify_4d_tensor(xt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_shape, _) = match classify_4d_tensor(yt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let expected_out = match compute_conv2d_out_dims(in_shape, fd, cd) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if out_shape != expected_out {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    let ws_bytes = match conv2d_gemm_workspace_bytes(in_shape, fd, out_shape) {
        Ok(v) => v,
        Err(e) => return e,
    };
    // SAFETY: `perfResults` has capacity for at least `requestedAlgoCount` (>=1) entries.
    unsafe {
        *returnedAlgoCount = 1;
        *perfResults = cudnnConvolutionFwdAlgoPerf_t {
            algo: cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_GEMM,
            status: cudnnStatus_t::CUDNN_STATUS_SUCCESS,
            time: 0.0,
            memory: ws_bytes,
            determinism: cudnnDeterminism_t::CUDNN_DETERMINISTIC,
            mathType: cudnnMathType_t::CUDNN_DEFAULT_MATH,
            reserved: [0; 3],
        };
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnConvolutionForward(
    handle: cudnnHandle_t,
    alpha: *const c_void,
    xDesc: cudnnTensorDescriptor_t,
    x: *const c_void,
    wDesc: cudnnFilterDescriptor_t,
    w: *const c_void,
    convDesc: cudnnConvolutionDescriptor_t,
    algo: cudnnConvolutionFwdAlgo_t,
    workSpace: *mut c_void,
    workSpaceSizeInBytes: usize,
    beta: *const c_void,
    yDesc: cudnnTensorDescriptor_t,
    y: *mut c_void,
) -> cudnnStatus_t {
    if handle.is_null()
        || xDesc.is_null()
        || wDesc.is_null()
        || convDesc.is_null()
        || yDesc.is_null()
        || x.is_null()
        || w.is_null()
        || y.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if !matches!(
        algo,
        cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM
            | cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM
            | cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_GEMM
    ) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED;
    }
    // SAFETY: `alpha` and `beta` validated inside `read_alpha_beta`.
    let (alpha_val, beta_val) = match unsafe { read_alpha_beta(alpha, beta) } {
        Ok(v) => v,
        Err(e) => return e,
    };

    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(h) = reg.handles.get(&(handle as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    };
    let Some(xt) = reg.tensors.get(&(xDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(fd) = reg.filters.get(&(wDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(cd) = reg.convs.get(&(convDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(yt) = reg.tensors.get(&(yDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };

    let (in_shape, in_layout) = match classify_4d_tensor(xt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_shape, out_layout) = match classify_4d_tensor(yt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let expected_out = match compute_conv2d_out_dims(in_shape, fd, cd) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if out_shape != expected_out {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    if xt.data_type != fd.data_type || xt.data_type != yt.data_type {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }

    let req_ws = match conv2d_gemm_workspace_bytes(in_shape, fd, out_shape) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if !workSpace.is_null() && workSpaceSizeInBytes < req_ws {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    }

    let x_prep =
        match prepare_4d_input_nchw_f32(h, x as CUdeviceptr, xt.data_type, in_shape, in_layout) {
            Ok(v) => v,
            Err(e) => return e,
        };
    let w_shape = [
        fd.dims[0] as usize,
        fd.dims[1] as usize,
        fd.dims[2] as usize,
        fd.dims[3] as usize,
    ];
    let w_layout = match fd.format {
        cudnnTensorFormat_t::CUDNN_TENSOR_NCHW => Layout4d::Nchw,
        cudnnTensorFormat_t::CUDNN_TENSOR_NHWC => Layout4d::Nhwc,
        _ => return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_LAYOUT,
    };
    let w_prep =
        match prepare_4d_input_nchw_f32(h, w as CUdeviceptr, fd.data_type, w_shape, w_layout) {
            Ok(v) => v,
            Err(e) => return e,
        };
    let y_staged = match stage_4d_output_nchw_f32(
        h,
        y as CUdeviceptr,
        yt.data_type,
        out_shape,
        out_layout,
        beta_val,
    ) {
        Ok(v) => v,
        Err(e) => return e,
    };

    // Allocate workspace if caller passed NULL (or workSpaceSizeInBytes == 0 with IMPLICIT_GEMM).
    let _internal_ws;
    let col_ptr = if !workSpace.is_null() && workSpaceSizeInBytes >= req_ws {
        workSpace as CUdeviceptr
    } else {
        _internal_ws = match GpuBuf::alloc(req_ws) {
            Ok(b) => b,
            Err(e) => return e,
        };
        _internal_ws.ptr
    };

    let n_batch = in_shape[0];
    let c_in = in_shape[1];
    let h_in = in_shape[2];
    let w_in = in_shape[3];
    let k_out = out_shape[1];
    let h_out = out_shape[2];
    let w_out = out_shape[3];
    let r_flt = w_shape[2];
    let s_flt = w_shape[3];

    let crs = c_in * r_flt * s_flt;
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;
    let in_img_stride_bytes = (c_in * hw_in * 4) as u64;
    let out_img_stride_bytes = (k_out * hw_out * 4) as u64;

    let mut c_u32 = c_in as u32;
    let mut h_u32 = h_in as u32;
    let mut w_u32 = w_in as u32;
    let mut r_u32 = r_flt as u32;
    let mut s_u32 = s_flt as u32;
    let mut pad_h_u32 = cd.pad_h as u32;
    let mut pad_w_u32 = cd.pad_w as u32;
    let mut sh_u32 = cd.stride_h as u32;
    let mut sw_u32 = cd.stride_w as u32;
    let mut dh_u32 = cd.dilation_h as u32;
    let mut dw_u32 = cd.dilation_w as u32;
    let mut ho_u32 = h_out as u32;
    let mut wo_u32 = w_out as u32;
    let mut flip_u32: u32 = if cd.mode == cudnnConvolutionMode_t::CUDNN_CONVOLUTION {
        1
    } else {
        0
    };

    let total_col = match u32::try_from(crs * hw_out) {
        Ok(v) => v,
        Err(_) => return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM,
    };

    let gemm_m = hw_out as c_int;
    let gemm_n = k_out as c_int;
    let gemm_k = crs as c_int;

    for b_idx in 0..n_batch {
        let mut im_ptr = x_prep.ptr_f32_nchw + (b_idx as u64) * in_img_stride_bytes;
        let mut col_arg = col_ptr;
        let mut im2col_params: [*mut c_void; 16] = [
            (&mut im_ptr as *mut CUdeviceptr).cast(),
            (&mut col_arg as *mut CUdeviceptr).cast(),
            (&mut c_u32 as *mut u32).cast(),
            (&mut h_u32 as *mut u32).cast(),
            (&mut w_u32 as *mut u32).cast(),
            (&mut r_u32 as *mut u32).cast(),
            (&mut s_u32 as *mut u32).cast(),
            (&mut pad_h_u32 as *mut u32).cast(),
            (&mut pad_w_u32 as *mut u32).cast(),
            (&mut sh_u32 as *mut u32).cast(),
            (&mut sw_u32 as *mut u32).cast(),
            (&mut dh_u32 as *mut u32).cast(),
            (&mut dw_u32 as *mut u32).cast(),
            (&mut ho_u32 as *mut u32).cast(),
            (&mut wo_u32 as *mut u32).cast(),
            (&mut flip_u32 as *mut u32).cast(),
        ];
        if let Err(e) = launch_1d(h.fn_im2col_f32, h.stream, total_col, &mut im2col_params) {
            return e;
        }

        // Row-major: Y_b[K_out, HW_out] = W[K_out, CRS] * Col[CRS, HW_out]
        // Column-major view: Y_b^T[HW_out, K_out] = Col^T[HW_out, CRS] * W^T[CRS, K_out]
        // with lda = HW_out, ldb = CRS, ldc = HW_out, CUBLAS_OP_N, CUBLAS_OP_N!
        let y_b_ptr =
            (y_staged.work_ptr_f32_nchw + (b_idx as u64) * out_img_stride_bytes) as *mut f32;
        // SAFETY: Device buffers `col_ptr`, `w_prep.ptr_f32_nchw`, and `y_b_ptr` are valid for `gemm_m x gemm_n x gemm_k`.
        let gemm_rc = unsafe {
            cublas_sgemm(
                h.cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                gemm_m,
                gemm_n,
                gemm_k,
                &alpha_val,
                col_ptr as *const f32,
                gemm_m,
                w_prep.ptr_f32_nchw as *const f32,
                gemm_k,
                &beta_val,
                y_b_ptr,
                gemm_m,
            )
        };
        if gemm_rc != CUBLAS_STATUS_SUCCESS {
            return cudnnStatus_t::CUDNN_STATUS_EXECUTION_FAILED_CUBLAS;
        }
    }

    if let Err(e) = commit_4d_output_nchw_f32(h, y_staged) {
        return e;
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

// ============================================================================
// Pooling Descriptors & Forward
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnCreatePoolingDescriptor(
    poolingDesc: *mut cudnnPoolingDescriptor_t,
) -> cudnnStatus_t {
    if poolingDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let raw = Box::into_raw(Box::new([0u8; 8])) as cudnnPoolingDescriptor_t;
    let Ok(mut reg) = registry().lock() else {
        // SAFETY: `raw` was just allocated.
        unsafe { drop(Box::from_raw(raw.cast::<[u8; 8]>())) };
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    reg.pools.insert(raw as usize, PoolingDescState::default());
    // SAFETY: `poolingDesc` is checked non-null.
    unsafe { *poolingDesc = raw };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnDestroyPoolingDescriptor(
    poolingDesc: cudnnPoolingDescriptor_t,
) -> cudnnStatus_t {
    if poolingDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let removed = {
        let Ok(mut reg) = registry().lock() else {
            return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
        };
        reg.pools.remove(&(poolingDesc as usize))
    };
    if removed.is_none() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    // SAFETY: `poolingDesc` was allocated by `cudnnCreatePoolingDescriptor`.
    unsafe { drop(Box::from_raw(poolingDesc.cast::<[u8; 8]>())) };
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cudnnSetPooling2dDescriptor(
    poolingDesc: cudnnPoolingDescriptor_t,
    mode: cudnnPoolingMode_t,
    maxpoolingNanOpt: cudnnNanPropagation_t,
    windowHeight: c_int,
    windowWidth: c_int,
    verticalPadding: c_int,
    horizontalPadding: c_int,
    verticalStride: c_int,
    horizontalStride: c_int,
) -> cudnnStatus_t {
    if poolingDesc.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if windowHeight <= 0
        || windowWidth <= 0
        || verticalPadding < 0
        || horizontalPadding < 0
        || verticalStride <= 0
        || horizontalStride <= 0
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    if !matches!(
        mode,
        cudnnPoolingMode_t::CUDNN_POOLING_MAX
            | cudnnPoolingMode_t::CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING
            | cudnnPoolingMode_t::CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING
            | cudnnPoolingMode_t::CUDNN_POOLING_MAX_DETERMINISTIC
    ) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED;
    }
    if !matches!(
        maxpoolingNanOpt,
        cudnnNanPropagation_t::CUDNN_NOT_PROPAGATE_NAN | cudnnNanPropagation_t::CUDNN_PROPAGATE_NAN
    ) {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    let Ok(mut reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.pools.get_mut(&(poolingDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    st.mode = mode;
    st.nan_opt = maxpoolingNanOpt;
    st.window_h = windowHeight;
    st.window_w = windowWidth;
    st.pad_h = verticalPadding;
    st.pad_w = horizontalPadding;
    st.stride_h = verticalStride;
    st.stride_w = horizontalStride;
    st.initialized = true;
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnGetPooling2dDescriptor(
    poolingDesc: cudnnPoolingDescriptor_t,
    mode: *mut cudnnPoolingMode_t,
    maxpoolingNanOpt: *mut cudnnNanPropagation_t,
    windowHeight: *mut c_int,
    windowWidth: *mut c_int,
    verticalPadding: *mut c_int,
    horizontalPadding: *mut c_int,
    verticalStride: *mut c_int,
    horizontalStride: *mut c_int,
) -> cudnnStatus_t {
    if poolingDesc.is_null()
        || mode.is_null()
        || maxpoolingNanOpt.is_null()
        || windowHeight.is_null()
        || windowWidth.is_null()
        || verticalPadding.is_null()
        || horizontalPadding.is_null()
        || verticalStride.is_null()
        || horizontalStride.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.pools.get(&(poolingDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    if !st.initialized {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    // SAFETY: All output pointers checked non-null.
    unsafe {
        *mode = st.mode;
        *maxpoolingNanOpt = st.nan_opt;
        *windowHeight = st.window_h;
        *windowWidth = st.window_w;
        *verticalPadding = st.pad_h;
        *horizontalPadding = st.pad_w;
        *verticalStride = st.stride_h;
        *horizontalStride = st.stride_w;
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

fn compute_pool2d_out_dims(
    in_shape: [usize; 4],
    p: &PoolingDescState,
) -> Result<[usize; 4], cudnnStatus_t> {
    if !p.initialized {
        return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM);
    }
    let num_h = (in_shape[2] as isize) + 2 * (p.pad_h as isize) - (p.window_h as isize);
    let num_w = (in_shape[3] as isize) + 2 * (p.pad_w as isize) - (p.window_w as isize);
    if num_h < 0 || num_w < 0 {
        return Err(cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH);
    }
    let h_out = (num_h as usize) / (p.stride_h as usize) + 1;
    let w_out = (num_w as usize) / (p.stride_w as usize) + 1;
    Ok([in_shape[0], in_shape[1], h_out, w_out])
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnGetPooling2dForwardOutputDim(
    poolingDesc: cudnnPoolingDescriptor_t,
    inputTensorDesc: cudnnTensorDescriptor_t,
    n: *mut c_int,
    c: *mut c_int,
    h: *mut c_int,
    w: *mut c_int,
) -> cudnnStatus_t {
    if poolingDesc.is_null()
        || inputTensorDesc.is_null()
        || n.is_null()
        || c.is_null()
        || h.is_null()
        || w.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(pd) = reg.pools.get(&(poolingDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(xt) = reg.tensors.get(&(inputTensorDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let (in_shape, _) = match classify_4d_tensor(xt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let out_shape = match compute_pool2d_out_dims(in_shape, pd) {
        Ok(v) => v,
        Err(e) => return e,
    };
    // SAFETY: All output pointers checked non-null.
    unsafe {
        *n = out_shape[0] as c_int;
        *c = out_shape[1] as c_int;
        *h = out_shape[2] as c_int;
        *w = out_shape[3] as c_int;
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnPoolingForward(
    handle: cudnnHandle_t,
    poolingDesc: cudnnPoolingDescriptor_t,
    alpha: *const c_void,
    xDesc: cudnnTensorDescriptor_t,
    x: *const c_void,
    beta: *const c_void,
    yDesc: cudnnTensorDescriptor_t,
    y: *mut c_void,
) -> cudnnStatus_t {
    if handle.is_null()
        || poolingDesc.is_null()
        || xDesc.is_null()
        || yDesc.is_null()
        || x.is_null()
        || y.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    // SAFETY: `alpha` and `beta` validated inside `read_alpha_beta`.
    let (mut alpha_val, mut beta_val) = match unsafe { read_alpha_beta(alpha, beta) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(h) = reg.handles.get(&(handle as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    };
    let Some(pd) = reg.pools.get(&(poolingDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(xt) = reg.tensors.get(&(xDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(yt) = reg.tensors.get(&(yDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let (in_shape, in_layout) = match classify_4d_tensor(xt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_shape, out_layout) = match classify_4d_tensor(yt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if xt.data_type != yt.data_type {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    let expected_out = match compute_pool2d_out_dims(in_shape, pd) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if out_shape != expected_out {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }

    let x_prep =
        match prepare_4d_input_nchw_f32(h, x as CUdeviceptr, xt.data_type, in_shape, in_layout) {
            Ok(v) => v,
            Err(e) => return e,
        };
    let y_staged = match stage_4d_output_nchw_f32(
        h,
        y as CUdeviceptr,
        yt.data_type,
        out_shape,
        out_layout,
        beta_val,
    ) {
        Ok(v) => v,
        Err(e) => return e,
    };

    let mut xp = x_prep.ptr_f32_nchw;
    let mut yp = y_staged.work_ptr_f32_nchw;
    let mut n_u32 = out_shape[0] as u32;
    let mut c_u32 = out_shape[1] as u32;
    let mut h_u32 = in_shape[2] as u32;
    let mut w_u32 = in_shape[3] as u32;
    let mut ho_u32 = out_shape[2] as u32;
    let mut wo_u32 = out_shape[3] as u32;
    let mut kh_u32 = pd.window_h as u32;
    let mut kw_u32 = pd.window_w as u32;
    let mut ph_u32 = pd.pad_h as u32;
    let mut pw_u32 = pd.pad_w as u32;
    let mut sh_u32 = pd.stride_h as u32;
    let mut sw_u32 = pd.stride_w as u32;
    let mut mode_u32 = pd.mode.0;
    let total_out = match u32::try_from(out_shape[0] * out_shape[1] * out_shape[2] * out_shape[3]) {
        Ok(v) => v,
        Err(_) => return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM,
    };
    let mut params: [*mut c_void; 17] = [
        (&mut xp as *mut CUdeviceptr).cast(),
        (&mut yp as *mut CUdeviceptr).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut c_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
        (&mut w_u32 as *mut u32).cast(),
        (&mut ho_u32 as *mut u32).cast(),
        (&mut wo_u32 as *mut u32).cast(),
        (&mut kh_u32 as *mut u32).cast(),
        (&mut kw_u32 as *mut u32).cast(),
        (&mut ph_u32 as *mut u32).cast(),
        (&mut pw_u32 as *mut u32).cast(),
        (&mut sh_u32 as *mut u32).cast(),
        (&mut sw_u32 as *mut u32).cast(),
        (&mut mode_u32 as *mut u32).cast(),
        (&mut alpha_val as *mut f32).cast(),
        (&mut beta_val as *mut f32).cast(),
    ];
    if let Err(e) = launch_1d(h.fn_pooling_f32, h.stream, total_out, &mut params) {
        return e;
    }
    if let Err(e) = commit_4d_output_nchw_f32(h, y_staged) {
        return e;
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

// ============================================================================
// Normalization: BatchNorm Inference & Softmax Forward
// ============================================================================

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnBatchNormalizationForwardInference(
    handle: cudnnHandle_t,
    mode: cudnnBatchNormMode_t,
    alpha: *const c_void,
    beta: *const c_void,
    xDesc: cudnnTensorDescriptor_t,
    x: *const c_void,
    yDesc: cudnnTensorDescriptor_t,
    y: *mut c_void,
    bnScaleBiasMeanVarDesc: cudnnTensorDescriptor_t,
    bnScale: *const c_void,
    bnBias: *const c_void,
    estimatedMean: *const c_void,
    estimatedVariance: *const c_void,
    epsilon: f64,
) -> cudnnStatus_t {
    if handle.is_null()
        || xDesc.is_null()
        || yDesc.is_null()
        || bnScaleBiasMeanVarDesc.is_null()
        || x.is_null()
        || y.is_null()
        || bnScale.is_null()
        || bnBias.is_null()
        || estimatedMean.is_null()
        || estimatedVariance.is_null()
    {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if epsilon < CUDNN_BN_MIN_EPSILON || !epsilon.is_finite() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    }
    let spatial = match mode {
        cudnnBatchNormMode_t::CUDNN_BATCHNORM_PER_ACTIVATION => 0u32,
        cudnnBatchNormMode_t::CUDNN_BATCHNORM_SPATIAL
        | cudnnBatchNormMode_t::CUDNN_BATCHNORM_SPATIAL_PERSISTENT => 1u32,
        _ => return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED,
    };
    // SAFETY: `alpha` and `beta` validated inside `read_alpha_beta`.
    let (mut alpha_val, mut beta_val) = match unsafe { read_alpha_beta(alpha, beta) } {
        Ok(v) => v,
        Err(e) => return e,
    };

    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(h) = reg.handles.get(&(handle as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    };
    let Some(xt) = reg.tensors.get(&(xDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(yt) = reg.tensors.get(&(yDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(bt) = reg.tensors.get(&(bnScaleBiasMeanVarDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let (in_shape, in_layout) = match classify_4d_tensor(xt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_shape, out_layout) = match classify_4d_tensor(yt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if in_shape != out_shape {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    if xt.data_type != yt.data_type {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    let (bn_shape, _) = match classify_4d_tensor(bt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if bt.data_type != cudnnDataType_t::CUDNN_DATA_FLOAT {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    let expected_bn = if spatial == 1 {
        [1, in_shape[1], 1, 1]
    } else {
        [1, in_shape[1], in_shape[2], in_shape[3]]
    };
    if bn_shape != expected_bn {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }

    let x_prep =
        match prepare_4d_input_nchw_f32(h, x as CUdeviceptr, xt.data_type, in_shape, in_layout) {
            Ok(v) => v,
            Err(e) => return e,
        };
    let y_staged = match stage_4d_output_nchw_f32(
        h,
        y as CUdeviceptr,
        yt.data_type,
        out_shape,
        out_layout,
        beta_val,
    ) {
        Ok(v) => v,
        Err(e) => return e,
    };

    let mut xp = x_prep.ptr_f32_nchw;
    let mut yp = y_staged.work_ptr_f32_nchw;
    let mut sp = bnScale as CUdeviceptr;
    let mut bp = bnBias as CUdeviceptr;
    let mut mp = estimatedMean as CUdeviceptr;
    let mut vp = estimatedVariance as CUdeviceptr;
    let mut n_u32 = in_shape[0] as u32;
    let mut c_u32 = in_shape[1] as u32;
    let mut hw_u32 = (in_shape[2] * in_shape[3]) as u32;
    let mut spatial_u32 = spatial;
    let mut eps_f32 = epsilon as f32;
    let total = match u32::try_from(in_shape[0] * in_shape[1] * in_shape[2] * in_shape[3]) {
        Ok(v) => v,
        Err(_) => return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM,
    };
    let mut params: [*mut c_void; 13] = [
        (&mut xp as *mut CUdeviceptr).cast(),
        (&mut yp as *mut CUdeviceptr).cast(),
        (&mut sp as *mut CUdeviceptr).cast(),
        (&mut bp as *mut CUdeviceptr).cast(),
        (&mut mp as *mut CUdeviceptr).cast(),
        (&mut vp as *mut CUdeviceptr).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut c_u32 as *mut u32).cast(),
        (&mut hw_u32 as *mut u32).cast(),
        (&mut spatial_u32 as *mut u32).cast(),
        (&mut eps_f32 as *mut f32).cast(),
        (&mut alpha_val as *mut f32).cast(),
        (&mut beta_val as *mut f32).cast(),
    ];
    if let Err(e) = launch_1d(h.fn_batchnorm_infer_f32, h.stream, total, &mut params) {
        return e;
    }
    if let Err(e) = commit_4d_output_nchw_f32(h, y_staged) {
        return e;
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudnnSoftmaxForward(
    handle: cudnnHandle_t,
    algo: cudnnSoftmaxAlgorithm_t,
    mode: cudnnSoftmaxMode_t,
    alpha: *const c_void,
    xDesc: cudnnTensorDescriptor_t,
    x: *const c_void,
    beta: *const c_void,
    yDesc: cudnnTensorDescriptor_t,
    y: *mut c_void,
) -> cudnnStatus_t {
    if handle.is_null() || xDesc.is_null() || yDesc.is_null() || x.is_null() || y.is_null() {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    if !matches!(
        algo,
        cudnnSoftmaxAlgorithm_t::CUDNN_SOFTMAX_FAST
            | cudnnSoftmaxAlgorithm_t::CUDNN_SOFTMAX_ACCURATE
            | cudnnSoftmaxAlgorithm_t::CUDNN_SOFTMAX_LOG
    ) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED;
    }
    if !matches!(
        mode,
        cudnnSoftmaxMode_t::CUDNN_SOFTMAX_MODE_INSTANCE
            | cudnnSoftmaxMode_t::CUDNN_SOFTMAX_MODE_CHANNEL
    ) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED;
    }
    // SAFETY: `alpha` and `beta` validated inside `read_alpha_beta`.
    let (mut alpha_val, mut beta_val) = match unsafe { read_alpha_beta(alpha, beta) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Ok(reg) = registry().lock() else {
        return cudnnStatus_t::CUDNN_STATUS_INTERNAL_ERROR;
    };
    let Some(h) = reg.handles.get(&(handle as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED;
    };
    let Some(xt) = reg.tensors.get(&(xDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let Some(yt) = reg.tensors.get(&(yDesc as usize)) else {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM;
    };
    let (in_shape, in_layout) = match classify_4d_tensor(xt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_shape, out_layout) = match classify_4d_tensor(yt) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if in_shape != out_shape {
        return cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    if xt.data_type != yt.data_type {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }

    let x_prep =
        match prepare_4d_input_nchw_f32(h, x as CUdeviceptr, xt.data_type, in_shape, in_layout) {
            Ok(v) => v,
            Err(e) => return e,
        };
    let y_staged = match stage_4d_output_nchw_f32(
        h,
        y as CUdeviceptr,
        yt.data_type,
        out_shape,
        out_layout,
        beta_val,
    ) {
        Ok(v) => v,
        Err(e) => return e,
    };

    let mut xp = x_prep.ptr_f32_nchw;
    let mut yp = y_staged.work_ptr_f32_nchw;
    let mut n_u32 = in_shape[0] as u32;
    let mut c_u32 = in_shape[1] as u32;
    let mut hw_u32 = (in_shape[2] * in_shape[3]) as u32;
    let mut mode_u32 = mode.0;
    let mut algo_u32 = algo.0;
    let num_slices = if mode == cudnnSoftmaxMode_t::CUDNN_SOFTMAX_MODE_INSTANCE {
        n_u32
    } else {
        n_u32 * hw_u32
    };
    let mut params: [*mut c_void; 9] = [
        (&mut xp as *mut CUdeviceptr).cast(),
        (&mut yp as *mut CUdeviceptr).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut c_u32 as *mut u32).cast(),
        (&mut hw_u32 as *mut u32).cast(),
        (&mut mode_u32 as *mut u32).cast(),
        (&mut algo_u32 as *mut u32).cast(),
        (&mut alpha_val as *mut f32).cast(),
        (&mut beta_val as *mut f32).cast(),
    ];
    if let Err(e) = launch_1d(h.fn_softmax_f32, h.stream, num_slices, &mut params) {
        return e;
    }
    if let Err(e) = commit_4d_output_nchw_f32(h, y_staged) {
        return e;
    }
    cudnnStatus_t::CUDNN_STATUS_SUCCESS
}

#[cfg(test)]
mod tests;
