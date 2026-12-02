#![allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]

//! Rust CUDA Runtime API (`libcudart`) compatibility layer for `amdrive`.
//!
//! Built directly on top of `amdrive-cuda` (Driver API) with automatic primary
//! context retention (`cuDevicePrimaryCtxRetain`) and per-runtime sticky error
//! state (`cudaGetLastError` / `cudaPeekAtLastError`).

pub mod abi;
mod driver_bridge;
mod fatbin;

use crate::abi::*;
use crate::driver_bridge::*;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};

struct RegisteredFatbin {
    ptx_nul: Option<Vec<u8>>,
    loaded_modules: BTreeMap<usize, u64>,
}

struct RegisteredFunction {
    fatbin_id: u64,
    device_name: CString,
}

struct RuntimeState {
    current_device: c_int,
    retained_primary_device: Option<c_int>,
    last_error: cudaError_t,
    next_fatbin_id: u64,
    fatbins: BTreeMap<u64, RegisteredFatbin>,
    host_functions: BTreeMap<usize, RegisteredFunction>,
}

impl RuntimeState {
    fn new() -> Self {
        Self {
            current_device: 0,
            retained_primary_device: None,
            last_error: cudaError_t::cudaSuccess,
            next_fatbin_id: 1,
            fatbins: BTreeMap::new(),
            host_functions: BTreeMap::new(),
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
pub unsafe extern "C" fn cudaDeviceGetAttribute(
    value: *mut c_int,
    attr: c_int,
    device: c_int,
) -> cudaError_t {
    if value.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_runtime_init() {
        return e;
    }
    let mut cu_dev: CUdevice = -1;
    // SAFETY: `cu_dev` is a valid stack slot.
    let rc = unsafe { cuDeviceGet(&mut cu_dev, device) };
    if rc != CUresult::CUDA_SUCCESS {
        return map_cu(rc);
    }
    // SAFETY: `value` was checked non-null.
    map_cu(unsafe { cuDeviceGetAttribute(value, attr, cu_dev) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaDeviceGetPCIBusId(
    pci_bus_id: *mut c_char,
    len: c_int,
    device: c_int,
) -> cudaError_t {
    if pci_bus_id.is_null() || len <= 0 {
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
    let (mut domain, mut bus, mut dev_id) = (0, 0, 0);
    // SAFETY: Valid stack slots.
    unsafe {
        let _ = cuDeviceGetAttribute(&mut domain, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, cu_dev);
        let _ = cuDeviceGetAttribute(&mut bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, cu_dev);
        let _ = cuDeviceGetAttribute(&mut dev_id, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, cu_dev);
    }
    let formatted = format!("{domain:04x}:{bus:02x}:{dev_id:02x}.0");
    let bytes = formatted.as_bytes();
    if (len as usize) <= bytes.len() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    // SAFETY: Caller guarantees `pci_bus_id` is writable for `len` bytes (> `bytes.len()`).
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), pci_bus_id.cast::<u8>(), bytes.len());
        *pci_bus_id.add(bytes.len()) = 0;
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaSetDeviceFlags(flags: c_uint) -> cudaError_t {
    if let Err(e) = ensure_runtime_init() {
        return e;
    }
    // Standard CUDA device flags bitmask (schedule + map host + lmem resize).
    if (flags & !0x1F) != 0 {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaDeviceReset() -> cudaError_t {
    let prev = {
        let Ok(mut st) = state().lock() else {
            return record_error(cudaError_t::cudaErrorUnknown);
        };
        for fb in st.fatbins.values_mut() {
            fb.loaded_modules.clear();
        }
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
pub unsafe extern "C" fn cudaHostAlloc(
    p_host: *mut *mut c_void,
    size: usize,
    flags: c_uint,
) -> cudaError_t {
    if p_host.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if size == 0 {
        // SAFETY: `p_host` was checked non-null.
        unsafe { *p_host = ptr::null_mut() };
        return cudaError_t::cudaSuccess;
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    // SAFETY: Forwarded directly to `cuMemHostAlloc`.
    map_cu(unsafe { cuMemHostAlloc(p_host, size, flags) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMallocHost(ptr_out: *mut *mut c_void, size: usize) -> cudaError_t {
    // SAFETY: Identical contract to `cudaHostAlloc` with flags = 0.
    unsafe { cudaHostAlloc(ptr_out, size, 0) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaFreeHost(ptr_in: *mut c_void) -> cudaError_t {
    if ptr_in.is_null() {
        return cudaError_t::cudaSuccess;
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuMemFreeHost(ptr_in))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaHostGetDevicePointer(
    p_device: *mut *mut c_void,
    p_host: *mut c_void,
    flags: c_uint,
) -> cudaError_t {
    if p_device.is_null() || p_host.is_null() || flags != 0 {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    let mut dptr: CUdeviceptr = 0;
    // SAFETY: `dptr` is a valid stack slot.
    let rc = unsafe { cuMemHostGetDevicePointer_v2(&mut dptr, p_host, flags) };
    if rc != CUresult::CUDA_SUCCESS {
        return map_cu(rc);
    }
    // SAFETY: `p_device` was checked non-null.
    unsafe { *p_device = dptr as *mut c_void };
    cudaError_t::cudaSuccess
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
pub unsafe extern "C" fn cudaMemcpyAsync(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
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
            // SAFETY: Forwarded to `cuMemcpyHtoDAsync_v2` (validates stream).
            map_cu(unsafe { cuMemcpyHtoDAsync_v2(dst as CUdeviceptr, src, count, stream) })
        }
        cudaMemcpyKind::cudaMemcpyDeviceToHost => {
            // SAFETY: Forwarded to `cuMemcpyDtoHAsync_v2` (validates stream).
            map_cu(unsafe { cuMemcpyDtoHAsync_v2(dst, src as CUdeviceptr, count, stream) })
        }
        cudaMemcpyKind::cudaMemcpyDeviceToDevice => map_cu(cuMemcpyDtoDAsync_v2(
            dst as CUdeviceptr,
            src as CUdeviceptr,
            count,
            stream,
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

#[unsafe(no_mangle)]
pub extern "C" fn cudaMemsetAsync(
    dev_ptr: *mut c_void,
    value: c_int,
    count: usize,
    stream: cudaStream_t,
) -> cudaError_t {
    if count == 0 {
        return cudaError_t::cudaSuccess;
    }
    if dev_ptr.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuMemsetD8Async(
        dev_ptr as CUdeviceptr,
        value as u8,
        count,
        stream,
    ))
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
pub extern "C" fn cudaStreamWaitEvent(
    stream: cudaStream_t,
    event: cudaEvent_t,
    flags: c_uint,
) -> cudaError_t {
    if event.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuStreamWaitEvent(stream, event, flags))
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaEventQuery(event: cudaEvent_t) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    map_cu(cuEventQuery(event))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaEventCreate(pevent: *mut cudaEvent_t) -> cudaError_t {
    // SAFETY: Delegates directly to `cudaEventCreateWithFlags` with flags = 0.
    unsafe { cudaEventCreateWithFlags(pevent, 0) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaEventCreateWithFlags(
    pevent: *mut cudaEvent_t,
    flags: c_uint,
) -> cudaError_t {
    if pevent.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    // SAFETY: `pevent` is non-null and ABI-identical to `*mut CUevent`.
    map_cu(unsafe { cuEventCreate(pevent, flags) })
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
// CUDA Fatbinary Registration ABI (`nvcc` / `clang --cuda` startup hooks)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn __cudaRegisterFatBinary(fat_cubin: *const c_void) -> *mut *mut c_void {
    // SAFETY: Caller passes a `__fatBinC_Wrapper_t` generated by nvcc/clang or C harness.
    let ptx_nul = unsafe { fatbin::extract_ptx_from_fatbin_wrapper(fat_cubin) }.ok();
    let Ok(mut st) = state().lock() else {
        return ptr::null_mut();
    };
    let id = st.next_fatbin_id;
    st.next_fatbin_id += 1;
    st.fatbins.insert(
        id,
        RegisteredFatbin {
            ptx_nul,
            loaded_modules: BTreeMap::new(),
        },
    );
    id as *mut *mut c_void
}

#[unsafe(no_mangle)]
pub extern "C" fn __cudaRegisterFatBinaryEnd(_fat_cubin_handle: *mut *mut c_void) {}

#[unsafe(no_mangle)]
pub extern "C" fn __cudaUnregisterFatBinary(fat_cubin_handle: *mut *mut c_void) {
    if fat_cubin_handle.is_null() {
        return;
    }
    let id = fat_cubin_handle as u64;
    let mods_to_unload: Vec<u64> = {
        let Ok(mut st) = state().lock() else {
            return;
        };
        st.host_functions.retain(|_, f| f.fatbin_id != id);
        st.fatbins
            .remove(&id)
            .map(|fb| fb.loaded_modules.into_values().collect())
            .unwrap_or_default()
    };
    for m in mods_to_unload {
        let _ = cuModuleUnload(m as CUmodule);
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __cudaRegisterFunction(
    fat_cubin_handle: *mut *mut c_void,
    host_fun: *const c_char,
    _device_fun: *mut c_char,
    device_name: *const c_char,
    _thread_limit: c_int,
    _tid: *mut c_void,
    _bid: *mut c_void,
    _bdim: *mut c_void,
    _gdim: *mut c_void,
    _wsize: *mut c_int,
) {
    if fat_cubin_handle.is_null() || host_fun.is_null() || device_name.is_null() {
        return;
    }
    // SAFETY: `device_name` is a NUL-terminated kernel symbol name per CUDA registration ABI.
    let Ok(name_str) = unsafe { CStr::from_ptr(device_name) }.to_str() else {
        return;
    };
    let Ok(cname) = CString::new(name_str) else {
        return;
    };
    if let Ok(mut st) = state().lock() {
        st.host_functions.insert(
            host_fun as usize,
            RegisteredFunction {
                fatbin_id: fat_cubin_handle as u64,
                device_name: cname,
            },
        );
    }
}

fn resolve_registered_kernel(func: *const c_void) -> Result<Option<CUfunction>, cudaError_t> {
    let mut cur_ctx: CUcontext = ptr::null_mut();
    // SAFETY: `cur_ctx` is a valid stack slot.
    let rc = unsafe { cuCtxGetCurrent(&mut cur_ctx) };
    if rc != CUresult::CUDA_SUCCESS || cur_ctx.is_null() {
        return Err(map_cu(rc));
    }
    let ctx_key = cur_ctx as usize;

    let (fatbin_id, device_name, existing_mod, ptx_bytes) = {
        let Ok(st) = state().lock() else {
            return Err(record_error(cudaError_t::cudaErrorUnknown));
        };
        let Some(rf) = st.host_functions.get(&(func as usize)) else {
            return Ok(None);
        };
        let Some(fb) = st.fatbins.get(&rf.fatbin_id) else {
            return Err(record_error(cudaError_t::cudaErrorInvalidDeviceFunction));
        };
        let existing = fb.loaded_modules.get(&ctx_key).copied();
        let ptx = if existing.is_none() {
            fb.ptx_nul.clone()
        } else {
            None
        };
        (rf.fatbin_id, rf.device_name.clone(), existing, ptx)
    };

    let hmod: CUmodule = if let Some(m) = existing_mod {
        m as CUmodule
    } else {
        let Some(ptx) = ptx_bytes else {
            return Err(record_error(cudaError_t::cudaErrorNoKernelImageForDevice));
        };
        let mut loaded_mod: CUmodule = ptr::null_mut();
        // SAFETY: `ptx` is NUL-terminated PTX source extracted from fatbin.
        let rc = unsafe { cuModuleLoadData(&mut loaded_mod, ptx.as_ptr().cast()) };
        if rc != CUresult::CUDA_SUCCESS {
            return Err(map_cu(rc));
        }
        if let Ok(mut st) = state().lock()
            && let Some(fb) = st.fatbins.get_mut(&fatbin_id)
        {
            fb.loaded_modules.insert(ctx_key, loaded_mod as u64);
        }
        loaded_mod
    };

    let mut hfunc: CUfunction = ptr::null_mut();
    // SAFETY: `hmod` is a valid loaded module and `device_name` is NUL-terminated.
    let rc = unsafe { cuModuleGetFunction(&mut hfunc, hmod, device_name.as_ptr()) };
    if rc != CUresult::CUDA_SUCCESS {
        return Err(map_cu(rc));
    }
    Ok(Some(hfunc))
}

// ============================================================================
// Kernel Launch & Occupancy
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    num_blocks: *mut c_int,
    _func: *const c_void,
    block_size: c_int,
    dynamic_smem_size: usize,
) -> cudaError_t {
    if num_blocks.is_null() || block_size <= 0 || block_size > 1024 || dynamic_smem_size > 65_536 {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    // Polaris 10 (`gfx803`): 4 SIMDs/CU * 10 max waves/SIMD = 40 wavefront64s per CU, 64 KiB LDS/CU.
    let waves_per_block = (block_size as usize).div_ceil(64);
    let by_waves = 40 / waves_per_block.max(1);
    let by_lds = 65_536usize
        .checked_div(dynamic_smem_size)
        .unwrap_or(by_waves);
    let active = by_waves.min(by_lds).max(1) as c_int;
    // SAFETY: `num_blocks` was checked non-null.
    unsafe { *num_blocks = active };
    cudaError_t::cudaSuccess
}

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
    let resolved = match resolve_registered_kernel(func) {
        Ok(Some(hfunc)) => hfunc,
        Ok(None) => func.cast_mut(),
        Err(e) => return e,
    };
    // SAFETY: Forwards resolved `CUfunction` and `args` directly to `amdrive_cuda::cuLaunchKernel`.
    map_cu(unsafe {
        cuLaunchKernel(
            resolved,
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

#[cfg(all(test, feature = "static-driver"))]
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
