//! C-ABI compatible cuDNN 9.x types, enums, and constants.
//!
//! Verified against `chelsea0x3b/cudarc@ec1cac71` (`cudnn-09010` / `cudnn-09021`)
//! and `vosen/ZLUDA@eb89ae3b` (`cuda_types/src/cudnn9.rs`).

use std::ffi::{c_int, c_uint, c_void};

pub type cudaStream_t = *mut c_void;

pub type cudnnHandle_t = *mut cudnnContext;
pub type cudnnTensorDescriptor_t = *mut cudnnTensorStruct;
pub type cudnnConvolutionDescriptor_t = *mut cudnnConvolutionStruct;
pub type cudnnPoolingDescriptor_t = *mut cudnnPoolingStruct;
pub type cudnnFilterDescriptor_t = *mut cudnnFilterStruct;
pub type cudnnActivationDescriptor_t = *mut cudnnActivationStruct;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct cudnnContext {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct cudnnTensorStruct {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct cudnnConvolutionStruct {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct cudnnPoolingStruct {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct cudnnFilterStruct {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct cudnnActivationStruct {
    _unused: [u8; 0],
}

pub const CUDNN_MAJOR: usize = 9;
pub const CUDNN_MINOR: usize = 1;
pub const CUDNN_PATCHLEVEL: usize = 0;
pub const CUDNN_VERSION: usize = CUDNN_MAJOR * 10000 + CUDNN_MINOR * 100 + CUDNN_PATCHLEVEL;
pub const CUDNN_DIM_MAX: usize = 8;
pub const CUDNN_BN_MIN_EPSILON: f64 = 0.0;
pub const AMDRIVE_CUDART_VERSION_FOR_CUDNN: usize = 12000;

/// cuDNN 9.x `cudnnStatus_t` error/status codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnStatus_t(pub c_uint);

impl cudnnStatus_t {
    pub const CUDNN_STATUS_SUCCESS: Self = Self(0);
    pub const CUDNN_STATUS_NOT_INITIALIZED: Self = Self(1001);
    pub const CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH: Self = Self(1002);
    pub const CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH: Self = Self(1003);
    pub const CUDNN_STATUS_DEPRECATED: Self = Self(1004);
    pub const CUDNN_STATUS_LICENSE_ERROR: Self = Self(1005);
    pub const CUDNN_STATUS_RUNTIME_IN_PROGRESS: Self = Self(1006);
    pub const CUDNN_STATUS_RUNTIME_FP_OVERFLOW: Self = Self(1007);
    pub const CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED: Self = Self(1008);
    pub const CUDNN_STATUS_BAD_PARAM: Self = Self(2000);
    pub const CUDNN_STATUS_INVALID_VALUE: Self = Self(2001);
    pub const CUDNN_STATUS_BAD_PARAM_NULL_POINTER: Self = Self(2002);
    pub const CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER: Self = Self(2003);
    pub const CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED: Self = Self(2004);
    pub const CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND: Self = Self(2005);
    pub const CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT: Self = Self(2006);
    pub const CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH: Self = Self(2007);
    pub const CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH: Self = Self(2008);
    pub const CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES: Self = Self(2009);
    pub const CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE: Self = Self(2010);
    pub const CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH: Self = Self(2011);
    pub const CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE: Self = Self(2012);
    pub const CUDNN_STATUS_NOT_SUPPORTED: Self = Self(3000);
    pub const CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN: Self = Self(3001);
    pub const CUDNN_STATUS_NOT_SUPPORTED_SHAPE: Self = Self(3002);
    pub const CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE: Self = Self(3003);
    pub const CUDNN_STATUS_NOT_SUPPORTED_LAYOUT: Self = Self(3004);
    pub const CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER: Self = Self(3005);
    pub const CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART: Self = Self(3006);
    pub const CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH: Self = Self(3007);
    pub const CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING: Self = Self(3008);
    pub const CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE: Self = Self(3009);
    pub const CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT: Self = Self(3010);
    pub const CUDNN_STATUS_NOT_SUPPORTED_PADDING: Self = Self(3011);
    pub const CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM: Self = Self(3012);
    pub const CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API: Self = Self(3013);
    pub const CUDNN_STATUS_INTERNAL_ERROR: Self = Self(4000);
    pub const CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED: Self = Self(4004);
    pub const CUDNN_STATUS_EXECUTION_FAILED: Self = Self(5000);
    pub const CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER: Self = Self(5001);
    pub const CUDNN_STATUS_EXECUTION_FAILED_CUBLAS: Self = Self(5002);
    // Alias for v8-style callers if needed internally
    pub const CUDNN_STATUS_ALLOC_FAILED: Self =
        Self::CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(non_upper_case_globals)]
#[repr(transparent)]
pub struct cudnnDataType_t(pub c_uint);

impl cudnnDataType_t {
    pub const CUDNN_DATA_FLOAT: Self = Self(0);
    pub const CUDNN_DATA_DOUBLE: Self = Self(1);
    pub const CUDNN_DATA_HALF: Self = Self(2);
    pub const CUDNN_DATA_INT8: Self = Self(3);
    pub const CUDNN_DATA_INT32: Self = Self(4);
    #[allow(non_upper_case_globals)]
    pub const CUDNN_DATA_INT8x4: Self = Self(5);
    pub const CUDNN_DATA_UINT8: Self = Self(6);
    #[allow(non_upper_case_globals)]
    pub const CUDNN_DATA_UINT8x4: Self = Self(7);
    #[allow(non_upper_case_globals)]
    pub const CUDNN_DATA_INT8x32: Self = Self(8);
    pub const CUDNN_DATA_BFLOAT16: Self = Self(9);
    pub const CUDNN_DATA_INT64: Self = Self(10);
    pub const CUDNN_DATA_BOOLEAN: Self = Self(11);
    pub const CUDNN_DATA_FP8_E4M3: Self = Self(12);
    pub const CUDNN_DATA_FP8_E5M2: Self = Self(13);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnTensorFormat_t(pub c_uint);

impl cudnnTensorFormat_t {
    pub const CUDNN_TENSOR_NCHW: Self = Self(0);
    pub const CUDNN_TENSOR_NHWC: Self = Self(1);
    pub const CUDNN_TENSOR_NCHW_VECT_C: Self = Self(2);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnNanPropagation_t(pub c_uint);

impl cudnnNanPropagation_t {
    pub const CUDNN_NOT_PROPAGATE_NAN: Self = Self(0);
    pub const CUDNN_PROPAGATE_NAN: Self = Self(1);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnDeterminism_t(pub c_uint);

impl cudnnDeterminism_t {
    pub const CUDNN_NON_DETERMINISTIC: Self = Self(0);
    pub const CUDNN_DETERMINISTIC: Self = Self(1);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnMathType_t(pub c_uint);

impl cudnnMathType_t {
    pub const CUDNN_DEFAULT_MATH: Self = Self(0);
    pub const CUDNN_TENSOR_OP_MATH: Self = Self(1);
    pub const CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION: Self = Self(2);
    pub const CUDNN_FMA_MATH: Self = Self(3);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnActivationMode_t(pub c_uint);

impl cudnnActivationMode_t {
    pub const CUDNN_ACTIVATION_SIGMOID: Self = Self(0);
    pub const CUDNN_ACTIVATION_RELU: Self = Self(1);
    pub const CUDNN_ACTIVATION_TANH: Self = Self(2);
    pub const CUDNN_ACTIVATION_CLIPPED_RELU: Self = Self(3);
    pub const CUDNN_ACTIVATION_ELU: Self = Self(4);
    pub const CUDNN_ACTIVATION_IDENTITY: Self = Self(5);
    pub const CUDNN_ACTIVATION_SWISH: Self = Self(6);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnConvolutionMode_t(pub c_uint);

impl cudnnConvolutionMode_t {
    pub const CUDNN_CONVOLUTION: Self = Self(0);
    pub const CUDNN_CROSS_CORRELATION: Self = Self(1);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnConvolutionFwdAlgo_t(pub c_uint);

impl cudnnConvolutionFwdAlgo_t {
    pub const CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM: Self = Self(0);
    pub const CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM: Self = Self(1);
    pub const CUDNN_CONVOLUTION_FWD_ALGO_GEMM: Self = Self(2);
    pub const CUDNN_CONVOLUTION_FWD_ALGO_DIRECT: Self = Self(3);
    pub const CUDNN_CONVOLUTION_FWD_ALGO_FFT: Self = Self(4);
    pub const CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING: Self = Self(5);
    pub const CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD: Self = Self(6);
    pub const CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED: Self = Self(7);
    pub const CUDNN_CONVOLUTION_FWD_ALGO_COUNT: Self = Self(8);
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct cudnnConvolutionFwdAlgoPerf_t {
    pub algo: cudnnConvolutionFwdAlgo_t,
    pub status: cudnnStatus_t,
    pub time: f32,
    pub memory: usize,
    pub determinism: cudnnDeterminism_t,
    pub mathType: cudnnMathType_t,
    pub reserved: [c_int; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnPoolingMode_t(pub c_uint);

impl cudnnPoolingMode_t {
    pub const CUDNN_POOLING_MAX: Self = Self(0);
    pub const CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING: Self = Self(1);
    pub const CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING: Self = Self(2);
    pub const CUDNN_POOLING_MAX_DETERMINISTIC: Self = Self(3);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnBatchNormMode_t(pub c_uint);

impl cudnnBatchNormMode_t {
    pub const CUDNN_BATCHNORM_PER_ACTIVATION: Self = Self(0);
    pub const CUDNN_BATCHNORM_SPATIAL: Self = Self(1);
    pub const CUDNN_BATCHNORM_SPATIAL_PERSISTENT: Self = Self(2);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnSoftmaxAlgorithm_t(pub c_uint);

impl cudnnSoftmaxAlgorithm_t {
    pub const CUDNN_SOFTMAX_FAST: Self = Self(0);
    pub const CUDNN_SOFTMAX_ACCURATE: Self = Self(1);
    pub const CUDNN_SOFTMAX_LOG: Self = Self(2);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct cudnnSoftmaxMode_t(pub c_uint);

impl cudnnSoftmaxMode_t {
    pub const CUDNN_SOFTMAX_MODE_INSTANCE: Self = Self(0);
    pub const CUDNN_SOFTMAX_MODE_CHANNEL: Self = Self(1);
}
