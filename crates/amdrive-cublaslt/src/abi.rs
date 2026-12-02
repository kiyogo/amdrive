#![allow(non_camel_case_types, non_snake_case)]

//! C-ABI compatible cuBLASLt types, constants, and opaque descriptor definitions.

use std::ffi::{c_int, c_void};

pub type cudaStream_t = *mut c_void;

/// Version reported by `cublasLtGetVersion()` (CUDA 11.8 / cuBLASLt 11.11 ABI family).
pub const AMDRIVE_CUBLASLT_VERSION: usize = 11_11_03;

/// Runtime version reported by `cublasLtGetCudartVersion()`.
pub const AMDRIVE_CUDART_VERSION_FOR_LT: usize = 11_080;

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct cublasStatus_t(pub c_int);

impl cublasStatus_t {
    pub const CUBLAS_STATUS_SUCCESS: Self = Self(0);
    pub const CUBLAS_STATUS_NOT_INITIALIZED: Self = Self(1);
    pub const CUBLAS_STATUS_ALLOC_FAILED: Self = Self(3);
    pub const CUBLAS_STATUS_INVALID_VALUE: Self = Self(7);
    pub const CUBLAS_STATUS_ARCH_MISMATCH: Self = Self(8);
    pub const CUBLAS_STATUS_MAPPING_ERROR: Self = Self(11);
    pub const CUBLAS_STATUS_EXECUTION_FAILED: Self = Self(13);
    pub const CUBLAS_STATUS_INTERNAL_ERROR: Self = Self(14);
    pub const CUBLAS_STATUS_NOT_SUPPORTED: Self = Self(15);
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct cublasOperation_t(pub c_int);

impl cublasOperation_t {
    pub const CUBLAS_OP_N: Self = Self(0);
    pub const CUBLAS_OP_T: Self = Self(1);
    pub const CUBLAS_OP_C: Self = Self(2);
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct cudaDataType_t(pub c_int);

impl cudaDataType_t {
    pub const CUDA_R_32F: Self = Self(0);
    pub const CUDA_R_64F: Self = Self(1);
    pub const CUDA_R_16F: Self = Self(2);
    pub const CUDA_R_8I: Self = Self(3);
    pub const CUDA_C_32F: Self = Self(4);
    pub const CUDA_R_8U: Self = Self(8);
    pub const CUDA_R_32I: Self = Self(10);
    pub const CUDA_R_16BF: Self = Self(14);
    pub const CUDA_R_8F_E4M3: Self = Self(28);
    pub const CUDA_R_8F_E5M2: Self = Self(29);
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct cublasComputeType_t(pub c_int);

impl cublasComputeType_t {
    pub const CUBLAS_COMPUTE_16F: Self = Self(64);
    pub const CUBLAS_COMPUTE_16F_PEDANTIC: Self = Self(65);
    pub const CUBLAS_COMPUTE_32F: Self = Self(68);
    pub const CUBLAS_COMPUTE_32F_PEDANTIC: Self = Self(69);
    pub const CUBLAS_COMPUTE_32F_FAST_16F: Self = Self(74);
    pub const CUBLAS_COMPUTE_32F_FAST_16BF: Self = Self(75);
    pub const CUBLAS_COMPUTE_32F_FAST_TF32: Self = Self(77);
    pub const CUBLAS_COMPUTE_64F: Self = Self(70);
    pub const CUBLAS_COMPUTE_32I: Self = Self(72);
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct cublasLtOrder_t(pub c_int);

impl cublasLtOrder_t {
    pub const CUBLASLT_ORDER_COL: Self = Self(0);
    pub const CUBLASLT_ORDER_ROW: Self = Self(1);
    pub const CUBLASLT_ORDER_COL32: Self = Self(2);
    pub const CUBLASLT_ORDER_COL4_4R2_8C: Self = Self(3);
    pub const CUBLASLT_ORDER_COL32_2R_4R4: Self = Self(4);
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct cublasLtPointerMode_t(pub c_int);

impl cublasLtPointerMode_t {
    pub const CUBLASLT_POINTER_MODE_HOST: Self = Self(0);
    pub const CUBLASLT_POINTER_MODE_DEVICE: Self = Self(1);
    pub const CUBLASLT_POINTER_MODE_DEVICE_VECTOR: Self = Self(2);
    pub const CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO: Self = Self(3);
    pub const CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST: Self = Self(4);
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct cublasLtMatrixLayoutAttribute_t(pub c_int);

impl cublasLtMatrixLayoutAttribute_t {
    pub const CUBLASLT_MATRIX_LAYOUT_TYPE: Self = Self(0);
    pub const CUBLASLT_MATRIX_LAYOUT_ORDER: Self = Self(1);
    pub const CUBLASLT_MATRIX_LAYOUT_ROWS: Self = Self(2);
    pub const CUBLASLT_MATRIX_LAYOUT_COLS: Self = Self(3);
    pub const CUBLASLT_MATRIX_LAYOUT_LD: Self = Self(4);
    pub const CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: Self = Self(5);
    pub const CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: Self = Self(6);
    pub const CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET: Self = Self(7);
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct cublasLtMatmulDescAttributes_t(pub c_int);

impl cublasLtMatmulDescAttributes_t {
    pub const CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: Self = Self(0);
    pub const CUBLASLT_MATMUL_DESC_SCALE_TYPE: Self = Self(1);
    pub const CUBLASLT_MATMUL_DESC_POINTER_MODE: Self = Self(2);
    pub const CUBLASLT_MATMUL_DESC_TRANSA: Self = Self(3);
    pub const CUBLASLT_MATMUL_DESC_TRANSB: Self = Self(4);
    pub const CUBLASLT_MATMUL_DESC_TRANSC: Self = Self(5);
    pub const CUBLASLT_MATMUL_DESC_FILL_MODE: Self = Self(6);
    pub const CUBLASLT_MATMUL_DESC_EPILOGUE: Self = Self(7);
    pub const CUBLASLT_MATMUL_DESC_BIAS_POINTER: Self = Self(8);
    pub const CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: Self = Self(10);
    pub const CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER: Self = Self(11);
    pub const CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: Self = Self(26);
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct cublasLtEpilogue_t(pub u32);

impl cublasLtEpilogue_t {
    pub const CUBLASLT_EPILOGUE_DEFAULT: Self = Self(1);
    pub const CUBLASLT_EPILOGUE_RELU: Self = Self(2);
    pub const CUBLASLT_EPILOGUE_BIAS: Self = Self(4);
    pub const CUBLASLT_EPILOGUE_RELU_BIAS: Self = Self(6);
    pub const CUBLASLT_EPILOGUE_GELU: Self = Self(32);
    pub const CUBLASLT_EPILOGUE_GELU_AUX: Self = Self(160);
    pub const CUBLASLT_EPILOGUE_GELU_BIAS: Self = Self(36);
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct cublasLtMatmulPreferenceAttributes_t(pub c_int);

impl cublasLtMatmulPreferenceAttributes_t {
    pub const CUBLASLT_MATMUL_PREF_SEARCH_MODE: Self = Self(0);
    pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: Self = Self(1);
    pub const CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK: Self = Self(3);
    pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES: Self = Self(5);
    pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES: Self = Self(6);
    pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES: Self = Self(7);
    pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES: Self = Self(8);
    pub const CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT: Self = Self(9);
}

#[repr(C)]
#[derive(Debug)]
pub struct cublasLtContext {
    _private: [u8; 0],
}

pub type cublasLtHandle_t = *mut cublasLtContext;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct cublasLtMatrixLayoutOpaque_t {
    pub data: [u64; 8],
}

pub type cublasLtMatrixLayout_t = *mut cublasLtMatrixLayoutOpaque_t;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct cublasLtMatmulDescOpaque_t {
    pub data: [u64; 32],
}

pub type cublasLtMatmulDesc_t = *mut cublasLtMatmulDescOpaque_t;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct cublasLtMatmulPreferenceOpaque_t {
    pub data: [u64; 8],
}

pub type cublasLtMatmulPreference_t = *mut cublasLtMatmulPreferenceOpaque_t;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct cublasLtMatmulAlgo_t {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct cublasLtMatmulHeuristicResult_t {
    pub algo: cublasLtMatmulAlgo_t,
    pub workspaceSize: usize,
    pub state: cublasStatus_t,
    pub wavesCount: f32,
    pub reserved: [c_int; 4],
}

impl Default for cublasLtMatmulHeuristicResult_t {
    fn default() -> Self {
        Self {
            algo: cublasLtMatmulAlgo_t::default(),
            workspaceSize: 0,
            state: cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
            wavesCount: 0.0,
            reserved: [0; 4],
        }
    }
}
