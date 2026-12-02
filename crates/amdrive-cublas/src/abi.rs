//! C-ABI compatible cuBLAS v2 types and numeric constants.
//!
//! Verified against NVIDIA `cublas_api.h` / `vosen/ZLUDA@eb89ae3b`.

use std::ffi::{c_int, c_uint, c_void};

pub type cublasHandle_t = *mut c_void;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum cublasStatus_t {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_ARCH_MISMATCH = 8,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 15,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cublasOperation_t(pub c_uint);

impl cublasOperation_t {
    pub const CUBLAS_OP_N: Self = Self(0);
    pub const CUBLAS_OP_T: Self = Self(1);
    pub const CUBLAS_OP_C: Self = Self(2);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cublasSideMode_t(pub c_uint);

impl cublasSideMode_t {
    pub const CUBLAS_SIDE_LEFT: Self = Self(0);
    pub const CUBLAS_SIDE_RIGHT: Self = Self(1);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cublasFillMode_t(pub c_uint);

impl cublasFillMode_t {
    pub const CUBLAS_FILL_MODE_LOWER: Self = Self(0);
    pub const CUBLAS_FILL_MODE_UPPER: Self = Self(1);
    pub const CUBLAS_FILL_MODE_FULL: Self = Self(2);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cublasDiagType_t(pub c_uint);

impl cublasDiagType_t {
    pub const CUBLAS_DIAG_NON_UNIT: Self = Self(0);
    pub const CUBLAS_DIAG_UNIT: Self = Self(1);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudaDataType_t(pub c_uint);

impl cudaDataType_t {
    pub const CUDA_R_32F: Self = Self(0);
    pub const CUDA_R_64F: Self = Self(1);
    pub const CUDA_R_16F: Self = Self(2);
    pub const CUDA_R_8I: Self = Self(3);
    pub const CUDA_R_32I: Self = Self(10);
    pub const CUDA_R_16BF: Self = Self(14);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cublasComputeType_t(pub c_int);

impl cublasComputeType_t {
    pub const CUBLAS_COMPUTE_16F: Self = Self(64);
    pub const CUBLAS_COMPUTE_16F_PEDANTIC: Self = Self(65);
    pub const CUBLAS_COMPUTE_32F: Self = Self(68);
    pub const CUBLAS_COMPUTE_32F_PEDANTIC: Self = Self(69);
    pub const CUBLAS_COMPUTE_64F: Self = Self(70);
    pub const CUBLAS_COMPUTE_32I: Self = Self(72);
    pub const CUBLAS_COMPUTE_32F_FAST_16F: Self = Self(74);
}

pub type cublasGemmAlgo_t = c_int;

pub const AMDRIVE_CUBLAS_VERSION: c_int = 11000;
