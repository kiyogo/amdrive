#![allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]

//! Rust CUDA Runtime API (`libcudart`) compatibility layer for `amdrive`.
//!
//! Built directly on top of `amdrive-cuda` (Driver API) with automatic primary
//! context retention (`cuDevicePrimaryCtxRetain`) and per-runtime sticky error
//! state (`cudaGetLastError` / `cudaPeekAtLastError`).

pub mod abi;

use crate::abi::*;
use amdrive_cuda::abi::*;
use amdrive_cuda::{
    cuCtxGetCurrent, cuCtxSetCurrent, cuCtxSynchronize, cuDeviceGet, cuDeviceGetAttribute,
    cuDeviceGetCount, cuDeviceGetName, cuDeviceGetUuid, cuDevicePrimaryCtxRelease_v2,
    cuDevicePrimaryCtxRetain, cuDeviceTotalMem_v2, cuDriverGetVersion, cuEventCreate,
    cuEventDestroy_v2, cuEventElapsedTime, cuEventRecord, cuEventSynchronize, cuInit,
    cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemGetInfo_v2, cuMemcpyDtoD_v2, cuMemcpyDtoH_v2,
    cuMemcpyHtoD_v2, cuMemsetD8_v2, cuStreamCreate, cuStreamDestroy_v2, cuStreamQuery,
    cuStreamSynchronize,
};
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};

struct RuntimeState {
    current_device: c_int,
    retained_primary_device: Option<c_int>,
    last_error: cudaError_t,
}

impl RuntimeState {
    fn new() -> Self {
        Self {
            current_device: 0,
            retained_primary_device: None,
            last_error: cudaError_t::cudaSuccess,
        }
    }
}

static STATE: OnceLock<Mutex<RuntimeState>> = OnceLock::new();

fn state() -> &'static Mutex<RuntimeState> {
    STATE.get_or_init(|| Mutex::new(RuntimeState::new()))
}

fn record_error(err: cudaError_t) -> cudaError_t {
    if err != cudaError_t::cudaSuccess
        && let Ok(mut st) = state().lock()
    {
        st.last_error = err;
    }
    err
}

fn ensure_runtime_init() -> Result<(), cudaError_t> {
    let rc = cuInit(0);
    if rc != CUresult::CUDA_SUCCESS {
        return Err(record_error(cudaError_t::from_cu(rc)));
    }
    Ok(())
}

fn ensure_primary_context() -> Result<(), cudaError_t> {
    ensure_runtime_init()?;
    let mut cur: CUcontext = ptr::null_mut();
    // SAFETY: `cur` is a valid stack slot.
    let rc = unsafe { cuCtxGetCurrent(&mut cur) };
    if rc != CUresult::CUDA_SUCCESS {
        return Err(record_error(cudaError_t::from_cu(rc)));
    }
    if !cur.is_null() {
        return Ok(());
    }

    let dev = {
        let Ok(st) = state().lock() else {
            return Err(cudaError_t::cudaErrorUnknown);
        };
        st.current_device
    };

    let mut cu_dev: CUdevice = -1;
    // SAFETY: `cu_dev` is a valid stack slot.
    let rc = unsafe { cuDeviceGet(&mut cu_dev, dev) };
    if rc != CUresult::CUDA_SUCCESS {
        return Err(record_error(cudaError_t::from_cu(rc)));
    }
    let mut pctx: CUcontext = ptr::null_mut();
    // SAFETY: `pctx` is a valid stack slot.
    let rc = unsafe { cuDevicePrimaryCtxRetain(&mut pctx, cu_dev) };
    if rc != CUresult::CUDA_SUCCESS {
        return Err(record_error(cudaError_t::from_cu(rc)));
    }
    let rc = cuCtxSetCurrent(pctx);
    if rc != CUresult::CUDA_SUCCESS {
        return Err(record_error(cudaError_t::from_cu(rc)));
    }
    if let Ok(mut st) = state().lock() {
        st.retained_primary_device = Some(cu_dev);
    }
    Ok(())
}

fn map_cu(rc: CUresult) -> cudaError_t {
    record_error(cudaError_t::from_cu(rc))
}

// ============================================================================
// Device & Version Management
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaRuntimeGetVersion(runtime_version: *mut c_int) -> cudaError_t {
    if runtime_version.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    // SAFETY: Checked non-null.
    unsafe { *runtime_version = AMDRIVE_REPORTED_CUDA_RUNTIME_VERSION };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaDriverGetVersion(driver_version: *mut c_int) -> cudaError_t {
    // SAFETY: Forwarded directly to `amdrive_cuda::cuDriverGetVersion`.
    map_cu(unsafe { cuDriverGetVersion(driver_version) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGetDeviceCount(count: *mut c_int) -> cudaError_t {
    if count.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_runtime_init() {
        return e;
    }
    // SAFETY: `count` was checked non-null.
    map_cu(unsafe { cuDeviceGetCount(count) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGetDevice(device: *mut c_int) -> cudaError_t {
    if device.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_runtime_init() {
        return e;
    }
    let Ok(st) = state().lock() else {
        return record_error(cudaError_t::cudaErrorUnknown);
    };
    // SAFETY: `device` was checked non-null.
    unsafe { *device = st.current_device };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaSetDevice(device: c_int) -> cudaError_t {
    if let Err(e) = ensure_runtime_init() {
        return e;
    }
    let mut cu_dev: CUdevice = -1;
    // SAFETY: `cu_dev` is a valid stack slot.
    let rc = unsafe { cuDeviceGet(&mut cu_dev, device) };
    if rc != CUresult::CUDA_SUCCESS {
        return map_cu(rc);
    }
    let mut pctx: CUcontext = ptr::null_mut();
    // SAFETY: `pctx` is a valid stack slot.
    let rc = unsafe { cuDevicePrimaryCtxRetain(&mut pctx, cu_dev) };
    if rc != CUresult::CUDA_SUCCESS {
        return map_cu(rc);
    }
    let rc = cuCtxSetCurrent(pctx);
    if rc != CUresult::CUDA_SUCCESS {
        return map_cu(rc);
    }
    if let Ok(mut st) = state().lock() {
        if let Some(prev) = st.retained_primary_device
            && prev != cu_dev
        {
            let _ = cuDevicePrimaryCtxRelease_v2(prev);
        }
        st.current_device = device;
        st.retained_primary_device = Some(cu_dev);
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGetDeviceProperties(
    prop: *mut cudaDeviceProp,
    device: c_int,
) -> cudaError_t {
    if prop.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_runtime_init() {
        return e;
    }
    let mut cu_dev: CUdevice = -1;
    // SAFETY: `cu_dev` is valid.
    let rc = unsafe { cuDeviceGet(&mut cu_dev, device) };
    if rc != CUresult::CUDA_SUCCESS {
        return map_cu(rc);
    }

    let mut out = cudaDeviceProp::default();
    // SAFETY: All destination pointers are valid fields of stack-allocated `out`.
    unsafe {
        let rc = cuDeviceGetName(out.name.as_mut_ptr(), out.name.len() as c_int, cu_dev);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu(rc);
        }
        let mut uuid = CUuuid { bytes: [0; 16] };
        if cuDeviceGetUuid(&mut uuid, cu_dev) == CUresult::CUDA_SUCCESS {
            out.uuid = uuid.bytes;
        }
        let _ = cuDeviceTotalMem_v2(&mut out.totalGlobalMem, cu_dev);

        let attr = |a: c_int| -> c_int {
            let mut v = 0;
            if cuDeviceGetAttribute(&mut v, a, cu_dev) == CUresult::CUDA_SUCCESS {
                v
            } else {
                0
            }
        };

        out.sharedMemPerBlock = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK) as usize;
        out.regsPerBlock = 65_536;
        out.warpSize = attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE);
        out.memPitch = 2_147_483_647;
        out.maxThreadsPerBlock = attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK);
        out.maxThreadsDim = [
            attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X),
            attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y),
            attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z),
        ];
        out.maxGridSize = [
            attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X),
            attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y),
            attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z),
        ];
        out.clockRate = attr(CU_DEVICE_ATTRIBUTE_CLOCK_RATE);
        out.totalConstMem = attr(CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY) as usize;
        out.major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        out.minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        out.multiProcessorCount = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
        out.pciBusID = attr(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID);
        out.pciDeviceID = attr(CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID);
        out.pciDomainID = attr(CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID);
        out.memoryClockRate = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);
        out.memoryBusWidth = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);

        *prop = out;
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaDeviceSynchronize() -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuCtxSynchronize())
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaDeviceReset() -> cudaError_t {
    let prev = {
        let Ok(mut st) = state().lock() else {
            return record_error(cudaError_t::cudaErrorUnknown);
        };
        st.retained_primary_device.take()
    };
    if let Some(dev) = prev {
        return map_cu(cuDevicePrimaryCtxRelease_v2(dev));
    }
    cudaError_t::cudaSuccess
}

// ============================================================================
// Memory Management
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> cudaError_t {
    if dev_ptr.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if size == 0 {
        // SAFETY: `dev_ptr` was checked non-null.
        unsafe { *dev_ptr = ptr::null_mut() };
        return cudaError_t::cudaSuccess;
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    let mut dptr: CUdeviceptr = 0;
    // SAFETY: `dptr` is a valid stack slot.
    let rc = unsafe { cuMemAlloc_v2(&mut dptr, size) };
    if rc != CUresult::CUDA_SUCCESS {
        return map_cu(rc);
    }
    // SAFETY: `dev_ptr` was checked non-null.
    unsafe { *dev_ptr = dptr as *mut c_void };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaFree(dev_ptr: *mut c_void) -> cudaError_t {
    if dev_ptr.is_null() {
        return cudaError_t::cudaSuccess;
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuMemFree_v2(dev_ptr as CUdeviceptr))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    // SAFETY: Forwarded directly to `cuMemGetInfo_v2`.
    map_cu(unsafe { cuMemGetInfo_v2(free, total) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMemcpy(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: cudaMemcpyKind,
) -> cudaError_t {
    if count == 0 {
        return cudaError_t::cudaSuccess;
    }
    if dst.is_null() || src.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    match kind {
        cudaMemcpyKind::cudaMemcpyHostToHost => {
            // SAFETY: Caller guarantees valid non-overlapping host buffers for `count` bytes.
            unsafe { ptr::copy_nonoverlapping(src.cast::<u8>(), dst.cast::<u8>(), count) };
            cudaError_t::cudaSuccess
        }
        cudaMemcpyKind::cudaMemcpyHostToDevice => {
            // SAFETY: Forwarded to `cuMemcpyHtoD_v2`.
            map_cu(unsafe { cuMemcpyHtoD_v2(dst as CUdeviceptr, src, count) })
        }
        cudaMemcpyKind::cudaMemcpyDeviceToHost => {
            // SAFETY: Forwarded to `cuMemcpyDtoH_v2`.
            map_cu(unsafe { cuMemcpyDtoH_v2(dst, src as CUdeviceptr, count) })
        }
        cudaMemcpyKind::cudaMemcpyDeviceToDevice => map_cu(cuMemcpyDtoD_v2(
            dst as CUdeviceptr,
            src as CUdeviceptr,
            count,
        )),
        cudaMemcpyKind::cudaMemcpyDefault => {
            record_error(cudaError_t::cudaErrorInvalidMemcpyDirection)
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaMemset(dev_ptr: *mut c_void, value: c_int, count: usize) -> cudaError_t {
    if count == 0 {
        return cudaError_t::cudaSuccess;
    }
    if dev_ptr.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuMemsetD8_v2(dev_ptr as CUdeviceptr, value as u8, count))
}

// ============================================================================
// Streams & Events
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaStreamCreate(pstream: *mut cudaStream_t) -> cudaError_t {
    // SAFETY: Delegates to `cudaStreamCreateWithFlags`.
    unsafe { cudaStreamCreateWithFlags(pstream, CU_STREAM_DEFAULT) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaStreamCreateWithFlags(
    pstream: *mut cudaStream_t,
    flags: c_uint,
) -> cudaError_t {
    if pstream.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    // SAFETY: `pstream` is non-null and ABI-identical to `*mut CUstream`.
    map_cu(unsafe { cuStreamCreate(pstream, flags) })
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaStreamDestroy(stream: cudaStream_t) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuStreamDestroy_v2(stream))
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaStreamSynchronize(stream: cudaStream_t) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuStreamSynchronize(stream))
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaStreamQuery(stream: cudaStream_t) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuStreamQuery(stream))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaEventCreate(pevent: *mut cudaEvent_t) -> cudaError_t {
    if pevent.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    // SAFETY: `pevent` is non-null and ABI-identical to `*mut CUevent`.
    map_cu(unsafe { cuEventCreate(pevent, 0) })
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaEventDestroy(event: cudaEvent_t) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuEventDestroy_v2(event))
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaEventRecord(event: cudaEvent_t, stream: cudaStream_t) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuEventRecord(event, stream))
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaEventSynchronize(event: cudaEvent_t) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuEventSynchronize(event))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaEventElapsedTime(
    ms: *mut f32,
    start: cudaEvent_t,
    end: cudaEvent_t,
) -> cudaError_t {
    if ms.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    // SAFETY: `ms` was checked non-null.
    map_cu(unsafe { cuEventElapsedTime(ms, start, end) })
}

// ============================================================================
// Kernel Launch
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaLaunchKernel(
    func: *const c_void,
    grid_dim: dim3,
    block_dim: dim3,
    args: *mut *mut c_void,
    shared_mem: usize,
    stream: cudaStream_t,
) -> cudaError_t {
    if func.is_null() || shared_mem > u32::MAX as usize {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    // SAFETY: Forwards `func` (`CUfunction`) and `args` directly to `amdrive_cuda::cuLaunchKernel`.
    map_cu(unsafe {
        cuLaunchKernel(
            func.cast_mut(),
            grid_dim.x,
            grid_dim.y,
            grid_dim.z,
            block_dim.x,
            block_dim.y,
            block_dim.z,
            shared_mem as c_uint,
            stream,
            args,
            ptr::null_mut(),
        )
    })
}

// ============================================================================
// Error Handling
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn cudaGetLastError() -> cudaError_t {
    let Ok(mut st) = state().lock() else {
        return cudaError_t::cudaErrorUnknown;
    };
    let prev = st.last_error;
    st.last_error = cudaError_t::cudaSuccess;
    prev
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaPeekAtLastError() -> cudaError_t {
    let Ok(st) = state().lock() else {
        return cudaError_t::cudaErrorUnknown;
    };
    st.last_error
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaGetErrorName(error: cudaError_t) -> *const c_char {
    error.as_name_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaGetErrorString(error: cudaError_t) -> *const c_char {
    error.as_string_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;
    use amdrive_cuda::{cuModuleGetFunction, cuModuleLoadData, cuModuleUnload};
    use amdrive_validation::compare_strict;
    use std::ffi::{CStr, CString};
    use std::path::Path;

    #[test]
    fn cudart_end_to_end_live_rx590_vector_add_i32_strict_pass() {
        let mut count = 0;
        assert_eq!(
            unsafe { cudaGetDeviceCount(&mut count) },
            cudaError_t::cudaSuccess
        );
        if count == 0 {
            return;
        }
        assert_eq!(cudaSetDevice(0), cudaError_t::cudaSuccess);

        let mut dev = -1;
        assert_eq!(unsafe { cudaGetDevice(&mut dev) }, cudaError_t::cudaSuccess);
        assert_eq!(dev, 0);

        let mut prop = cudaDeviceProp::default();
        assert_eq!(
            unsafe { cudaGetDeviceProperties(&mut prop, 0) },
            cudaError_t::cudaSuccess
        );
        let name = unsafe { CStr::from_ptr(prop.name.as_ptr()) }
            .to_str()
            .expect("utf8");
        assert!(name.contains("AMD Radeon"), "unexpected name: {name}");
        assert_eq!(prop.warpSize, 64);
        assert_eq!(prop.multiProcessorCount, 36);
        assert_eq!(prop.sharedMemPerBlock, 65_536);

        let ptx_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/cuda-api/vector_add_i32.ptx");
        let ptx_cstr = CString::new(std::fs::read_to_string(ptx_path).expect("ptx")).expect("cstr");
        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        unsafe {
            assert_eq!(
                cuModuleLoadData(&mut module, ptx_cstr.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut func, module, c"vector_add_i32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
        }

        let n_elems = 65_536usize;
        let byte_len = n_elems * 4;
        let seed: u32 = 0x2026_0590;
        let lcg = |mut x: u32, cnt: usize| -> Vec<u32> {
            let mut out = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                out.push(x);
            }
            out
        };
        let host_a: Vec<i32> = lcg(seed, n_elems)
            .into_iter()
            .map(|v| ((v & 0xFFFF) as i32) - 32768)
            .collect();
        let host_b: Vec<i32> = lcg(seed ^ 0xA5A5_5A5A, n_elems)
            .into_iter()
            .map(|v| (((v >> 8) & 0xFFFF) as i32) - 32768)
            .collect();

        let mut d_a: *mut c_void = ptr::null_mut();
        let mut d_b: *mut c_void = ptr::null_mut();
        let mut d_out: *mut c_void = ptr::null_mut();
        let mut stream: cudaStream_t = ptr::null_mut();
        let mut ev0: cudaEvent_t = ptr::null_mut();
        let mut ev1: cudaEvent_t = ptr::null_mut();

        unsafe {
            assert_eq!(cudaMalloc(&mut d_a, byte_len), cudaError_t::cudaSuccess);
            assert_eq!(cudaMalloc(&mut d_b, byte_len), cudaError_t::cudaSuccess);
            assert_eq!(cudaMalloc(&mut d_out, byte_len), cudaError_t::cudaSuccess);
            assert_eq!(
                cudaMemcpy(
                    d_a,
                    host_a.as_ptr().cast(),
                    byte_len,
                    cudaMemcpyKind::cudaMemcpyHostToDevice
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(
                cudaMemcpy(
                    d_b,
                    host_b.as_ptr().cast(),
                    byte_len,
                    cudaMemcpyKind::cudaMemcpyHostToDevice
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(cudaMemset(d_out, 0, byte_len), cudaError_t::cudaSuccess);
            assert_eq!(cudaStreamCreate(&mut stream), cudaError_t::cudaSuccess);
            assert_eq!(cudaEventCreate(&mut ev0), cudaError_t::cudaSuccess);
            assert_eq!(cudaEventCreate(&mut ev1), cudaError_t::cudaSuccess);

            let mut d_a_u64 = d_a as u64;
            let mut d_b_u64 = d_b as u64;
            let mut d_out_u64 = d_out as u64;
            let mut n_u32 = n_elems as u32;
            let mut args: [*mut c_void; 4] = [
                (&mut d_a_u64 as *mut u64).cast(),
                (&mut d_b_u64 as *mut u64).cast(),
                (&mut d_out_u64 as *mut u64).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(cudaEventRecord(ev0, stream), cudaError_t::cudaSuccess);
            assert_eq!(
                cudaLaunchKernel(
                    func,
                    dim3 {
                        x: 1024,
                        y: 1,
                        z: 1
                    },
                    dim3 { x: 64, y: 1, z: 1 },
                    args.as_mut_ptr(),
                    0,
                    stream
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(cudaEventRecord(ev1, stream), cudaError_t::cudaSuccess);
            assert_eq!(cudaStreamSynchronize(stream), cudaError_t::cudaSuccess);
            assert_eq!(cudaDeviceSynchronize(), cudaError_t::cudaSuccess);

            let mut ms = -1.0f32;
            assert_eq!(
                cudaEventElapsedTime(&mut ms, ev0, ev1),
                cudaError_t::cudaSuccess
            );
            assert!(ms >= 0.0 && ms.is_finite());

            let mut host_out = vec![0u8; byte_len];
            assert_eq!(
                cudaMemcpy(
                    host_out.as_mut_ptr().cast(),
                    d_out,
                    byte_len,
                    cudaMemcpyKind::cudaMemcpyDeviceToHost
                ),
                cudaError_t::cudaSuccess
            );
            let golden = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../artifacts/reference/vector_add_i32/output.bin");
            let ref_bytes = std::fs::read(golden).expect("read golden");
            let rep = compare_strict("cudart_vector_add_i32", &ref_bytes, &host_out, 8);
            assert!(
                rep.passed && rep.different_bytes == 0,
                "cudart STRICT mismatch: {} diff bytes",
                rep.different_bytes
            );

            // Verify sticky error tracking
            assert_eq!(cudaSetDevice(99), cudaError_t::cudaErrorInvalidDevice);
            assert_eq!(cudaPeekAtLastError(), cudaError_t::cudaErrorInvalidDevice);
            assert_eq!(cudaGetLastError(), cudaError_t::cudaErrorInvalidDevice);
            assert_eq!(cudaGetLastError(), cudaError_t::cudaSuccess);
            assert_eq!(
                CStr::from_ptr(cudaGetErrorName(cudaError_t::cudaErrorInvalidDevice))
                    .to_str()
                    .expect("utf8"),
                "cudaErrorInvalidDevice"
            );

            assert_eq!(cudaEventDestroy(ev1), cudaError_t::cudaSuccess);
            assert_eq!(cudaEventDestroy(ev0), cudaError_t::cudaSuccess);
            assert_eq!(cudaStreamDestroy(stream), cudaError_t::cudaSuccess);
            assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
            assert_eq!(cudaFree(d_out), cudaError_t::cudaSuccess);
            assert_eq!(cudaFree(d_b), cudaError_t::cudaSuccess);
            assert_eq!(cudaFree(d_a), cudaError_t::cudaSuccess);
            assert_eq!(cudaDeviceReset(), cudaError_t::cudaSuccess);
        }
    }
}
