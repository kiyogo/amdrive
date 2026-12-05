#![allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]

//! Rust CUDA Runtime API (`libcudart`) compatibility layer for `amdrive`.
//!
//! Built directly on top of `amdrive-cuda` (Driver API) with automatic primary
//! context retention (`cuDevicePrimaryCtxRetain`) and per-runtime sticky error
//! state (`cudaGetLastError` / `cudaPeekAtLastError`).

pub mod abi;
mod driver_bridge;
mod fatbin;
mod graph;
mod mempool;

pub use graph::*;
pub use mempool::*;

use crate::abi::*;
use crate::driver_bridge::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug)]
struct LaunchCallConfig {
    grid_dim: dim3,
    block_dim: dim3,
    shared_mem: usize,
    stream: cudaStream_t,
}

thread_local! {
    static CALL_CONFIG_STACK: RefCell<Vec<LaunchCallConfig>> = const { RefCell::new(Vec::new()) };
}

struct RegisteredFatbin {
    ptx_nul: Option<Vec<u8>>,
    loaded_modules: BTreeMap<usize, u64>,
}

struct RegisteredFunction {
    fatbin_id: u64,
    device_name: CString,
}

#[derive(Clone, Copy, Debug, Default)]
struct FuncAttrOverride {
    max_dynamic_shared_size_bytes: Option<c_int>,
    preferred_shmem_carveout: Option<c_int>,
}

#[derive(Clone, Copy, Debug)]
struct RegisteredHostRange {
    size: usize,
    _flags: c_uint,
    locked: bool,
}

#[derive(Clone, Debug)]
struct RegisteredVar {
    fatbin_id: u64,
    _host_var: usize,
    _device_name: CString,
    _size: usize,
    _constant: c_int,
    _global: c_int,
}

struct RuntimeState {
    current_device: c_int,
    retained_primary_device: Option<c_int>,
    last_error: cudaError_t,
    next_fatbin_id: u64,
    fatbins: BTreeMap<u64, RegisteredFatbin>,
    host_functions: BTreeMap<usize, RegisteredFunction>,
    registered_vars: BTreeMap<usize, RegisteredVar>,
    func_attr_overrides: BTreeMap<usize, FuncAttrOverride>,
    registered_host_ranges: BTreeMap<usize, RegisteredHostRange>,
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
            registered_vars: BTreeMap::new(),
            func_attr_overrides: BTreeMap::new(),
            registered_host_ranges: BTreeMap::new(),
        }
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn mlock(addr: *const c_void, len: usize) -> c_int;
    fn munlock(addr: *const c_void, len: usize) -> c_int;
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
        out.textureAlignment = 512;
        out.texturePitchAlignment = 32;
        out.deviceOverlap = 1;
        out.multiProcessorCount = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
        out.integrated = attr(18);
        out.canMapHostMemory = attr(19);
        out.computeMode = attr(20);
        out.surfaceAlignment = 512;
        out.concurrentKernels = attr(31);
        out.pciBusID = attr(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID);
        out.pciDeviceID = attr(CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID);
        out.pciDomainID = attr(CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID);
        out.asyncEngineCount = 1;
        out.unifiedAddressing = attr(41);
        out.memoryClockRate = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);
        out.memoryBusWidth = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);
        out.l2CacheSize = attr(38);
        out.maxThreadsPerMultiProcessor = 2048;
        out.sharedMemPerMultiprocessor = attr(81) as usize;
        out.regsPerMultiprocessor = attr(82);
        out.managedMemory = attr(83);
        out.isMultiGpuBoard = attr(84);
        out.hostNativeAtomicSupported = attr(86);
        out.concurrentManagedAccess = attr(89);
        out.cooperativeLaunch = attr(95);
        out.cooperativeMultiDeviceLaunch = attr(96);
        out.sharedMemPerBlockOptin = attr(97) as usize;
        out.maxBlocksPerMultiProcessor = 16;
        out.reservedSharedMemPerBlock = attr(111) as usize;

        *prop = out;
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaDeviceSynchronize() -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    let _ = graph::invalidate_capture_if_active(ptr::null_mut());
    let rc = map_cu(cuCtxSynchronize());
    if rc == cudaError_t::cudaSuccess {
        mempool::trim_all_pools_to_threshold();
    }
    rc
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
pub unsafe extern "C" fn cudaDeviceCanAccessPeer(
    can_access_peer: *mut c_int,
    device: c_int,
    peer_device: c_int,
) -> cudaError_t {
    if can_access_peer.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_runtime_init() {
        return e;
    }
    let mut count = 0;
    // SAFETY: `count` is a valid stack slot.
    let rc = unsafe { cuDeviceGetCount(&mut count) };
    if rc != CUresult::CUDA_SUCCESS {
        return map_cu(rc);
    }
    if device < 0 || peer_device < 0 || device >= count || peer_device >= count {
        return record_error(cudaError_t::cudaErrorInvalidDevice);
    }
    // Honest single-GPU Vulkan/Polaris capability: no P2P peer access.
    // SAFETY: `can_access_peer` was checked non-null.
    unsafe { *can_access_peer = 0 };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaDeviceEnablePeerAccess(peer_device: c_int, flags: c_uint) -> cudaError_t {
    if flags != 0 {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_runtime_init() {
        return e;
    }
    let mut count = 0;
    // SAFETY: `count` is a valid stack slot.
    let rc = unsafe { cuDeviceGetCount(&mut count) };
    if rc != CUresult::CUDA_SUCCESS {
        return map_cu(rc);
    }
    if peer_device < 0 || peer_device >= count {
        return record_error(cudaError_t::cudaErrorInvalidDevice);
    }
    record_error(cudaError_t::cudaErrorPeerAccessUnsupported)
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
    let (prev, cur_dev) = {
        let Ok(mut st) = state().lock() else {
            return record_error(cudaError_t::cudaErrorUnknown);
        };
        for fb in st.fatbins.values_mut() {
            fb.loaded_modules.clear();
        }
        st.func_attr_overrides.clear();
        (st.retained_primary_device.take(), st.current_device)
    };
    graph::on_device_reset();
    mempool::reset_pools_for_device(cur_dev);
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
pub unsafe extern "C" fn cudaHostRegister(
    ptr_in: *mut c_void,
    size: usize,
    flags: c_uint,
) -> cudaError_t {
    if ptr_in.is_null() || size == 0 {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let known_flags = CUDA_HOST_REGISTER_PORTABLE
        | CUDA_HOST_REGISTER_MAPPED
        | CUDA_HOST_REGISTER_IO_MEMORY
        | CUDA_HOST_REGISTER_READ_ONLY;
    if (flags & !known_flags) != 0 {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    // Honest capability check: Vulkan Track A does not back arbitrary `malloc` ranges with
    // a real zero-copy GPU VA or MMIO mapping without `VK_EXT_external_memory_host`.
    if (flags & (CUDA_HOST_REGISTER_MAPPED | CUDA_HOST_REGISTER_IO_MEMORY)) != 0 {
        return record_error(cudaError_t::cudaErrorNotSupported);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }

    let start = ptr_in as usize;
    let Some(end) = start.checked_add(size) else {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    };

    let check_overlap = {
        let Ok(mut st) = state().lock() else {
            return record_error(cudaError_t::cudaErrorUnknown);
        };
        let overlapping = st
            .registered_host_ranges
            .iter()
            .any(|(&existing_start, range)| {
                let existing_end = existing_start.saturating_add(range.size);
                start < existing_end && existing_start < end
            });
        if overlapping {
            Err(cudaError_t::cudaErrorHostMemoryAlreadyRegistered)
        } else {
            #[cfg(unix)]
            // SAFETY: Caller guarantees `[ptr_in, ptr_in + size)` is a valid host allocation.
            // Best-effort `mlock` pins pages when RLIMIT_MEMLOCK permits.
            let locked = unsafe { mlock(ptr_in.cast_const(), size) } == 0;
            #[cfg(not(unix))]
            let locked = false;

            st.registered_host_ranges.insert(
                start,
                RegisteredHostRange {
                    size,
                    _flags: flags,
                    locked,
                },
            );
            Ok(())
        }
    };
    match check_overlap {
        Ok(()) => cudaError_t::cudaSuccess,
        Err(err) => record_error(err),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaHostUnregister(ptr_in: *mut c_void) -> cudaError_t {
    if ptr_in.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = ensure_primary_context() {
        return e;
    }

    let addr = ptr_in as usize;
    let res = {
        let Ok(mut st) = state().lock() else {
            return record_error(cudaError_t::cudaErrorUnknown);
        };
        let Some(entry) = st.registered_host_ranges.remove(&addr) else {
            drop(st);
            return record_error(cudaError_t::cudaErrorHostMemoryNotRegistered);
        };
        let page_mask = !4095usize;
        let p_start = addr & page_mask;
        let p_end = addr.saturating_add(entry.size).saturating_add(4095) & page_mask;
        let other_shares_page = entry.locked
            && st.registered_host_ranges.iter().any(|(&os, oe)| {
                if !oe.locked {
                    return false;
                }
                let op_start = os & page_mask;
                let op_end = os.saturating_add(oe.size).saturating_add(4095) & page_mask;
                p_start < op_end && op_start < p_end
            });
        (entry, other_shares_page)
    };
    let (removed, shared_page_locked) = res;

    #[cfg(unix)]
    if removed.locked && !shared_page_locked {
        // SAFETY: Matches the exact `[ptr_in, ptr_in + removed.size)` range locked by `mlock`.
        let _ = unsafe { munlock(ptr_in.cast_const(), removed.size) };
    }
    #[cfg(not(unix))]
    let _ = (removed, shared_page_locked);

    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMallocManaged(
    dev_ptr: *mut *mut c_void,
    size: usize,
    flags: c_uint,
) -> cudaError_t {
    if dev_ptr.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let _ = (size, flags);
    // Honest capability check: Track A Vulkan backend does not provide coherent page-faulting
    // Unified Managed Memory between host CPU and Polaris VRAM.
    record_error(cudaError_t::cudaErrorNotSupported)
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

pub(crate) unsafe fn execute_memcpy_1d_direct(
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
pub unsafe extern "C" fn cudaMemcpyAsync(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    if let Some(rc) = graph::try_capture_memcpy_1d(dst, src, count, kind, stream) {
        return rc;
    }
    // SAFETY: Caller guarantees pointer/count contract for `kind`.
    unsafe { execute_memcpy_1d_direct(dst, src, count, kind, stream) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn execute_memcpy_2d_direct(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> cudaError_t {
    if kind == cudaMemcpyKind::cudaMemcpyDefault {
        return record_error(cudaError_t::cudaErrorInvalidMemcpyDirection);
    }
    if width > dpitch || width > spitch {
        return record_error(cudaError_t::cudaErrorInvalidPitchValue);
    }
    if !stream.is_null() && !matches!(stream as usize, 1 | 2) {
        let q = cuStreamQuery(stream);
        if q != CUresult::CUDA_SUCCESS && q != CUresult::CUDA_ERROR_NOT_READY {
            return map_cu(q);
        }
    }
    if width == 0 || height == 0 {
        return cudaError_t::cudaSuccess;
    }
    if dst.is_null() || src.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let Some(dst_span) = (height - 1)
        .checked_mul(dpitch)
        .and_then(|o| o.checked_add(width))
    else {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    };
    let Some(src_span) = (height - 1)
        .checked_mul(spitch)
        .and_then(|o| o.checked_add(width))
    else {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    };
    let _ = (dst_span, src_span);

    // Fast path: tightly packed contiguous 2D regions transfer in a single operation.
    if dpitch == width && spitch == width {
        let Some(total) = width.checked_mul(height) else {
            return record_error(cudaError_t::cudaErrorInvalidValue);
        };
        // SAFETY: Validated non-null pointers, contiguous layout, and valid stream.
        return unsafe { execute_memcpy_1d_direct(dst, src, total, kind, stream) };
    }

    match kind {
        cudaMemcpyKind::cudaMemcpyHostToHost => {
            for row in 0..height {
                // SAFETY: Caller guarantees valid non-overlapping pitched host buffers.
                unsafe {
                    ptr::copy_nonoverlapping(
                        src.cast::<u8>().add(row * spitch),
                        dst.cast::<u8>().add(row * dpitch),
                        width,
                    );
                }
            }
            cudaError_t::cudaSuccess
        }
        cudaMemcpyKind::cudaMemcpyHostToDevice => {
            let dst_base = dst as CUdeviceptr;
            for row in 0..height {
                let Some(dst_addr) = dst_base.checked_add((row * dpitch) as u64) else {
                    return record_error(cudaError_t::cudaErrorInvalidValue);
                };
                // SAFETY: Row pointer is within validated pitched host buffer `[src, src + src_span)`.
                let rc = unsafe {
                    cuMemcpyHtoDAsync_v2(
                        dst_addr,
                        src.cast::<u8>().add(row * spitch).cast(),
                        width,
                        stream,
                    )
                };
                if rc != CUresult::CUDA_SUCCESS {
                    return map_cu(rc);
                }
            }
            cudaError_t::cudaSuccess
        }
        cudaMemcpyKind::cudaMemcpyDeviceToHost => {
            let src_base = src as CUdeviceptr;
            for row in 0..height {
                let Some(src_addr) = src_base.checked_add((row * spitch) as u64) else {
                    return record_error(cudaError_t::cudaErrorInvalidValue);
                };
                // SAFETY: Row pointer is within validated pitched host buffer `[dst, dst + dst_span)`.
                let rc = unsafe {
                    cuMemcpyDtoHAsync_v2(
                        dst.cast::<u8>().add(row * dpitch).cast(),
                        src_addr,
                        width,
                        stream,
                    )
                };
                if rc != CUresult::CUDA_SUCCESS {
                    return map_cu(rc);
                }
            }
            cudaError_t::cudaSuccess
        }
        cudaMemcpyKind::cudaMemcpyDeviceToDevice => {
            let dst_base = dst as CUdeviceptr;
            let src_base = src as CUdeviceptr;
            for row in 0..height {
                let Some(dst_addr) = dst_base.checked_add((row * dpitch) as u64) else {
                    return record_error(cudaError_t::cudaErrorInvalidValue);
                };
                let Some(src_addr) = src_base.checked_add((row * spitch) as u64) else {
                    return record_error(cudaError_t::cudaErrorInvalidValue);
                };
                let rc = cuMemcpyDtoDAsync_v2(dst_addr, src_addr, width, stream);
                if rc != CUresult::CUDA_SUCCESS {
                    return map_cu(rc);
                }
            }
            cudaError_t::cudaSuccess
        }
        cudaMemcpyKind::cudaMemcpyDefault => {
            record_error(cudaError_t::cudaErrorInvalidMemcpyDirection)
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMemcpy2DAsync(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    if let Some(rc) =
        graph::try_capture_memcpy_2d(dst, dpitch, src, spitch, width, height, kind, stream)
    {
        return rc;
    }
    // SAFETY: Caller guarantees pitched buffer contracts.
    unsafe { execute_memcpy_2d_direct(dst, dpitch, src, spitch, width, height, kind, stream) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMemcpyPeerAsync(
    _dst: *mut c_void,
    dst_device: c_int,
    _src: *const c_void,
    src_device: c_int,
    _count: usize,
    _stream: cudaStream_t,
) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    let mut count = 0;
    // SAFETY: `count` is a valid stack slot.
    let rc = unsafe { cuDeviceGetCount(&mut count) };
    if rc != CUresult::CUDA_SUCCESS {
        return map_cu(rc);
    }
    if dst_device < 0
        || src_device < 0
        || dst_device >= count
        || src_device >= count
        || dst_device != src_device
    {
        return record_error(cudaError_t::cudaErrorInvalidDevice);
    }
    record_error(cudaError_t::cudaErrorInvalidDevice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMemcpy2D(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: cudaMemcpyKind,
) -> cudaError_t {
    // SAFETY: Delegates directly to `cudaMemcpy2DAsync` on the default stream and synchronizes.
    let rc = unsafe {
        cudaMemcpy2DAsync(
            dst,
            dpitch,
            src,
            spitch,
            width,
            height,
            kind,
            ptr::null_mut(),
        )
    };
    if rc != cudaError_t::cudaSuccess {
        return rc;
    }
    if kind != cudaMemcpyKind::cudaMemcpyHostToHost && width > 0 && height > 0 {
        return map_cu(cuCtxSynchronize());
    }
    cudaError_t::cudaSuccess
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
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    if let Some(rc) = graph::try_capture_memset(dev_ptr, value, count, stream) {
        return rc;
    }
    if count == 0 {
        return cudaError_t::cudaSuccess;
    }
    if dev_ptr.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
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
    graph::on_stream_destroy(stream);
    map_cu(cuStreamDestroy_v2(stream))
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaStreamSynchronize(stream: cudaStream_t) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    if graph::invalidate_capture_if_active(stream) {
        return record_error(cudaError_t::cudaErrorStreamCaptureUnsupported);
    }
    let rc = map_cu(cuStreamSynchronize(stream));
    if rc == cudaError_t::cudaSuccess {
        mempool::trim_all_pools_to_threshold();
    }
    rc
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaStreamQuery(stream: cudaStream_t) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    if graph::invalidate_capture_if_active(stream) {
        return record_error(cudaError_t::cudaErrorStreamCaptureUnsupported);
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
    if let Some(rc) = graph::try_capture_stream_wait_event(stream, event, flags) {
        return rc;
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
    if let Some(rc) = graph::try_capture_event_record(event, stream) {
        return rc;
    }
    map_cu(cuEventRecord(event, stream))
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaEventSynchronize(event: cudaEvent_t) -> cudaError_t {
    if let Err(e) = ensure_primary_context() {
        return e;
    }
    let rc = map_cu(cuEventSynchronize(event));
    if rc == cudaError_t::cudaSuccess {
        mempool::trim_all_pools_to_threshold();
    }
    rc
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
        st.registered_vars.retain(|_, v| v.fatbin_id != id);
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
pub unsafe extern "C" fn __cudaRegisterVar(
    fat_cubin_handle: *mut *mut c_void,
    host_var: *mut c_char,
    _device_address: *mut c_char,
    device_name: *const c_char,
    _ext: c_int,
    size: usize,
    constant: c_int,
    global: c_int,
) {
    if fat_cubin_handle.is_null() || host_var.is_null() || device_name.is_null() {
        return;
    }
    // SAFETY: `device_name` is a NUL-terminated variable symbol name per CUDA registration ABI.
    let Ok(name_str) = unsafe { CStr::from_ptr(device_name) }.to_str() else {
        return;
    };
    let Ok(cname) = CString::new(name_str) else {
        return;
    };
    if let Ok(mut st) = state().lock() {
        let key = host_var as usize;
        st.registered_vars.insert(
            key,
            RegisteredVar {
                fatbin_id: fat_cubin_handle as u64,
                _host_var: key,
                _device_name: cname,
                _size: size,
                _constant: constant,
                _global: global,
            },
        );
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn __cudaPushCallConfiguration(
    grid_dim: dim3,
    block_dim: dim3,
    shared_mem: usize,
    stream: cudaStream_t,
) -> c_uint {
    CALL_CONFIG_STACK.with(|stack| {
        stack.borrow_mut().push(LaunchCallConfig {
            grid_dim,
            block_dim,
            shared_mem,
            stream,
        });
    });
    cudaError_t::cudaSuccess as c_uint
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn __cudaPopCallConfiguration(
    grid_dim: *mut dim3,
    block_dim: *mut dim3,
    shared_mem: *mut usize,
    stream: *mut cudaStream_t,
) -> cudaError_t {
    if grid_dim.is_null() || block_dim.is_null() || shared_mem.is_null() || stream.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let popped = CALL_CONFIG_STACK.with(|stack| stack.borrow_mut().pop());
    let Some(cfg) = popped else {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    };
    // SAFETY: All four output pointers were checked non-null.
    unsafe {
        *grid_dim = cfg.grid_dim;
        *block_dim = cfg.block_dim;
        *shared_mem = cfg.shared_mem;
        *stream = cfg.stream;
    }
    cudaError_t::cudaSuccess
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

    let lookup = {
        let Ok(st) = state().lock() else {
            return Err(record_error(cudaError_t::cudaErrorUnknown));
        };
        let Some(rf) = st.host_functions.get(&(func as usize)) else {
            return Ok(None);
        };
        if let Some(fb) = st.fatbins.get(&rf.fatbin_id) {
            let existing = fb.loaded_modules.get(&ctx_key).copied();
            let ptx = if existing.is_none() {
                fb.ptx_nul.clone()
            } else {
                None
            };
            Ok((rf.fatbin_id, rf.device_name.clone(), existing, ptx))
        } else {
            Err(cudaError_t::cudaErrorInvalidDeviceFunction)
        }
    };
    let (fatbin_id, device_name, existing_mod, ptx_bytes) = match lookup {
        Ok(v) => v,
        Err(err) => return Err(record_error(err)),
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
// Kernel Attributes, Launch & Occupancy
// ============================================================================

fn map_func_cu(rc: CUresult) -> cudaError_t {
    match rc {
        CUresult::CUDA_ERROR_INVALID_HANDLE | CUresult::CUDA_ERROR_NOT_FOUND => {
            record_error(cudaError_t::cudaErrorInvalidDeviceFunction)
        }
        other => map_cu(other),
    }
}

fn resolve_function_handle(func: *const c_void) -> Result<CUfunction, cudaError_t> {
    if func.is_null() {
        return Err(record_error(cudaError_t::cudaErrorInvalidDeviceFunction));
    }
    ensure_primary_context()?;
    match resolve_registered_kernel(func) {
        Ok(Some(hfunc)) => Ok(hfunc),
        Ok(None) => Ok(func.cast_mut()),
        Err(e) => Err(e),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaFuncGetAttributes(
    attr: *mut cudaFuncAttributes,
    func: *const c_void,
) -> cudaError_t {
    if attr.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let resolved = match resolve_function_handle(func) {
        Ok(h) => h,
        Err(e) => return e,
    };

    let query = |a: c_int| -> Result<c_int, cudaError_t> {
        let mut val: c_int = 0;
        // SAFETY: `val` is a valid stack slot and `resolved` is a candidate `CUfunction`.
        let rc = unsafe { cuFuncGetAttribute(&mut val, a, resolved) };
        if rc != CUresult::CUDA_SUCCESS {
            return Err(map_func_cu(rc));
        }
        Ok(val)
    };

    let shared_size = match query(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES) {
        Ok(v) => v.max(0) as usize,
        Err(e) => return e,
    };
    let const_size = match query(CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES) {
        Ok(v) => v.max(0) as usize,
        Err(e) => return e,
    };
    let local_size = match query(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES) {
        Ok(v) => v.max(0) as usize,
        Err(e) => return e,
    };
    let max_threads = match query(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let num_regs = match query(CU_FUNC_ATTRIBUTE_NUM_REGS) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let ptx_version = match query(CU_FUNC_ATTRIBUTE_PTX_VERSION) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let binary_version = match query(CU_FUNC_ATTRIBUTE_BINARY_VERSION) {
        Ok(v) => v,
        Err(e) => return e,
    };

    let default_max_dyn = POLARIS_MAX_SHARED_MEM_PER_BLOCK.saturating_sub(shared_size) as c_int;
    let ov = state()
        .lock()
        .ok()
        .and_then(|st| st.func_attr_overrides.get(&(resolved as usize)).copied())
        .unwrap_or_default();

    let out = cudaFuncAttributes {
        sharedSizeBytes: shared_size,
        constSizeBytes: const_size,
        localSizeBytes: local_size,
        maxThreadsPerBlock: max_threads,
        numRegs: num_regs,
        ptxVersion: ptx_version,
        binaryVersion: binary_version,
        cacheModeCA: 0,
        maxDynamicSharedSizeBytes: ov.max_dynamic_shared_size_bytes.unwrap_or(default_max_dyn),
        preferredShmemCarveout: ov
            .preferred_shmem_carveout
            .unwrap_or(CUDA_SHAREDMEM_CARVEOUT_DEFAULT),
    };
    // SAFETY: `attr` was checked non-null.
    unsafe { *attr = out };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaFuncSetAttribute(
    func: *const c_void,
    attr: c_int,
    value: c_int,
) -> cudaError_t {
    let resolved = match resolve_function_handle(func) {
        Ok(h) => h,
        Err(e) => return e,
    };
    // Verify `resolved` is a genuine loaded kernel and read its static LDS usage.
    let mut static_shared: c_int = 0;
    // SAFETY: `static_shared` is a valid stack slot.
    let rc = unsafe {
        cuFuncGetAttribute(
            &mut static_shared,
            CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
            resolved,
        )
    };
    if rc != CUresult::CUDA_SUCCESS {
        return map_func_cu(rc);
    }
    let static_bytes = static_shared.max(0) as usize;

    match attr {
        CUDA_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE => {
            if value < 0 {
                return record_error(cudaError_t::cudaErrorInvalidValue);
            }
            let requested = value as usize;
            if requested.saturating_add(static_bytes) > POLARIS_MAX_SHARED_MEM_PER_BLOCK {
                return record_error(cudaError_t::cudaErrorInvalidValue);
            }
            let Ok(mut st) = state().lock() else {
                return record_error(cudaError_t::cudaErrorUnknown);
            };
            st.func_attr_overrides
                .entry(resolved as usize)
                .or_default()
                .max_dynamic_shared_size_bytes = Some(value);
            cudaError_t::cudaSuccess
        }
        CUDA_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT => {
            if value != CUDA_SHAREDMEM_CARVEOUT_DEFAULT && !(0..=100).contains(&value) {
                return record_error(cudaError_t::cudaErrorInvalidValue);
            }
            let Ok(mut st) = state().lock() else {
                return record_error(cudaError_t::cudaErrorUnknown);
            };
            st.func_attr_overrides
                .entry(resolved as usize)
                .or_default()
                .preferred_shmem_carveout = Some(value);
            cudaError_t::cudaSuccess
        }
        _ => record_error(cudaError_t::cudaErrorInvalidValue),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    num_blocks: *mut c_int,
    func: *const c_void,
    block_size: c_int,
    dynamic_smem_size: usize,
) -> cudaError_t {
    // SAFETY: Delegates directly to `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags`.
    unsafe {
        cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
            num_blocks,
            func,
            block_size,
            dynamic_smem_size,
            CUDA_OCCUPANCY_DEFAULT,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    num_blocks: *mut c_int,
    _func: *const c_void,
    block_size: c_int,
    dynamic_smem_size: usize,
    flags: c_uint,
) -> cudaError_t {
    if (flags & !(CUDA_OCCUPANCY_DEFAULT | CUDA_OCCUPANCY_DISABLE_CACHING_OVERRIDE)) != 0 {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if num_blocks.is_null()
        || block_size <= 0
        || block_size > 1024
        || dynamic_smem_size > POLARIS_MAX_SHARED_MEM_PER_BLOCK
    {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    // Polaris 10 (`gfx803`): 4 SIMDs/CU * 10 max waves/SIMD = 40 wavefront64s per CU, 64 KiB LDS/CU.
    let waves_per_block = (block_size as usize).div_ceil(64);
    let by_waves = 40 / waves_per_block.max(1);
    let by_lds = POLARIS_MAX_SHARED_MEM_PER_BLOCK
        .checked_div(dynamic_smem_size)
        .unwrap_or(by_waves);
    let active = by_waves.min(by_lds).max(1) as c_int;
    // SAFETY: `num_blocks` was checked non-null.
    unsafe { *num_blocks = active };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaLaunchCooperativeKernel(
    func: *const c_void,
    _grid_dim: dim3,
    _block_dim: dim3,
    _args: *mut *mut c_void,
    _shared_mem: usize,
    _stream: cudaStream_t,
) -> cudaError_t {
    if func.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidDeviceFunction);
    }
    // Honest capability check: Track A Vulkan compute dispatches do not support grid-wide cooperative sync.
    record_error(cudaError_t::cudaErrorNotSupported)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaLaunchKernelExC(
    config: *const c_void,
    func: *const c_void,
    _args: *mut *mut c_void,
) -> cudaError_t {
    if config.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if func.is_null() {
        return record_error(cudaError_t::cudaErrorInvalidDeviceFunction);
    }
    // Honest capability check: CUDA 11.8+ extended launch attributes/clusters are not supported.
    record_error(cudaError_t::cudaErrorNotSupported)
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
    if let Some(rc) = graph::try_capture_kernel(func, grid_dim, block_dim, args, shared_mem, stream)
    {
        return rc;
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

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn cudart_end_to_end_live_rx590_vector_add_i32_strict_pass() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

    #[test]
    fn cudart_phase3_func_attributes_host_register_and_memcpy2d_live_rx590() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(std::mem::size_of::<cudaFuncAttributes>(), 56);

        let mut count = 0;
        assert_eq!(
            unsafe { cudaGetDeviceCount(&mut count) },
            cudaError_t::cudaSuccess
        );
        if count == 0 {
            return;
        }
        assert_eq!(cudaSetDevice(0), cudaError_t::cudaSuccess);

        // 1. cudaFuncGetAttributes & cudaFuncSetAttribute (direct CUfunction + fatbin host stub)
        let ptx_lds = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/cuda-api/shared_reverse_i32.ptx");
        let ptx_text = std::fs::read_to_string(ptx_lds).expect("read shared_reverse_i32.ptx");
        let ptx_cstr = CString::new(ptx_text.clone()).expect("cstr");
        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        unsafe {
            assert_eq!(
                cuModuleLoadData(&mut module, ptx_cstr.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut func, module, c"shared_reverse_i32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );

            let mut attrs = cudaFuncAttributes::default();
            assert_eq!(
                cudaFuncGetAttributes(&mut attrs, func.cast_const()),
                cudaError_t::cudaSuccess
            );
            assert_eq!(attrs.maxThreadsPerBlock, 1024);
            assert!(attrs.numRegs > 0, "expected positive VGPR count");
            assert_eq!(attrs.ptxVersion, 70);
            assert_eq!(attrs.binaryVersion, 61);
            assert_eq!(attrs.constSizeBytes, 0);
            assert_eq!(
                attrs.maxDynamicSharedSizeBytes as usize,
                POLARIS_MAX_SHARED_MEM_PER_BLOCK.saturating_sub(attrs.sharedSizeBytes)
            );
            assert_eq!(
                attrs.preferredShmemCarveout,
                CUDA_SHAREDMEM_CARVEOUT_DEFAULT
            );

            // Update maxDynamicSharedMemorySize and PreferredSharedMemoryCarveout
            let valid_dyn = 32_768;
            assert_eq!(
                cudaFuncSetAttribute(
                    func.cast_const(),
                    CUDA_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE,
                    valid_dyn
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(
                cudaFuncSetAttribute(
                    func.cast_const(),
                    CUDA_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    50
                ),
                cudaError_t::cudaSuccess
            );
            let mut attrs2 = cudaFuncAttributes::default();
            assert_eq!(
                cudaFuncGetAttributes(&mut attrs2, func.cast_const()),
                cudaError_t::cudaSuccess
            );
            assert_eq!(attrs2.maxDynamicSharedSizeBytes, valid_dyn);
            assert_eq!(attrs2.preferredShmemCarveout, 50);

            // Honest bounds & invalid attribute rejection
            assert_eq!(
                cudaFuncSetAttribute(
                    func.cast_const(),
                    CUDA_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE,
                    POLARIS_MAX_SHARED_MEM_PER_BLOCK as c_int + 1
                ),
                cudaError_t::cudaErrorInvalidValue
            );
            assert_eq!(
                cudaFuncSetAttribute(
                    func.cast_const(),
                    CUDA_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE,
                    -4
                ),
                cudaError_t::cudaErrorInvalidValue
            );
            assert_eq!(
                cudaFuncSetAttribute(
                    func.cast_const(),
                    CUDA_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    101
                ),
                cudaError_t::cudaErrorInvalidValue
            );
            assert_eq!(
                cudaFuncSetAttribute(func.cast_const(), 999, 0),
                cudaError_t::cudaErrorInvalidValue
            );
            assert_eq!(
                cudaFuncGetAttributes(ptr::null_mut(), func.cast_const()),
                cudaError_t::cudaErrorInvalidValue
            );
            assert_eq!(
                cudaFuncGetAttributes(&mut attrs2, ptr::null()),
                cudaError_t::cudaErrorInvalidDeviceFunction
            );
            assert_eq!(
                cudaFuncGetAttributes(&mut attrs2, 0xDEADusize as *const c_void),
                cudaError_t::cudaErrorInvalidDeviceFunction
            );

            // Test registered host stub resolution via __cudaRegisterFatBinary/__cudaRegisterFunction
            #[repr(C)]
            struct FakeFatbinWrapper {
                magic: u32,
                version: u32,
                data: *const c_void,
                filename: *const c_void,
            }
            let wrapper = FakeFatbinWrapper {
                magic: fatbin::FATBINC_MAGIC,
                version: 1,
                data: ptx_cstr.as_ptr().cast(),
                filename: ptr::null(),
            };
            let fb_handle = __cudaRegisterFatBinary((&wrapper as *const FakeFatbinWrapper).cast());
            assert!(!fb_handle.is_null());
            let fake_host_stub = 0x1234_5678usize as *const c_char;
            __cudaRegisterFunction(
                fb_handle,
                fake_host_stub,
                ptr::null_mut(),
                c"shared_reverse_i32".as_ptr(),
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            let mut stub_attrs = cudaFuncAttributes::default();
            assert_eq!(
                cudaFuncGetAttributes(&mut stub_attrs, fake_host_stub.cast()),
                cudaError_t::cudaSuccess
            );
            assert_eq!(stub_attrs.maxThreadsPerBlock, 1024);
            assert_eq!(stub_attrs.ptxVersion, 70);
            assert_eq!(stub_attrs.binaryVersion, 61);
            __cudaUnregisterFatBinary(fb_handle);
            assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
        }

        // 2. cudaHostRegister & cudaHostUnregister
        unsafe {
            let mut host_buf = vec![0xA5u8; 8192];
            let base_ptr = host_buf.as_mut_ptr().cast::<c_void>();
            assert_eq!(
                cudaHostRegister(ptr::null_mut(), 4096, CUDA_HOST_REGISTER_DEFAULT),
                cudaError_t::cudaErrorInvalidValue
            );
            assert_eq!(
                cudaHostRegister(base_ptr, 0, CUDA_HOST_REGISTER_DEFAULT),
                cudaError_t::cudaErrorInvalidValue
            );
            // Mapped / IoMemory MUST be honestly rejected as unsupported without real zero-copy VA
            assert_eq!(
                cudaHostRegister(base_ptr, 4096, CUDA_HOST_REGISTER_MAPPED),
                cudaError_t::cudaErrorNotSupported
            );
            assert_eq!(
                cudaHostRegister(base_ptr, 4096, CUDA_HOST_REGISTER_IO_MEMORY),
                cudaError_t::cudaErrorNotSupported
            );
            assert_eq!(
                cudaHostRegister(base_ptr, 4096, 0x8000),
                cudaError_t::cudaErrorInvalidValue
            );

            assert_eq!(
                cudaHostRegister(
                    base_ptr,
                    4096,
                    CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_READ_ONLY
                ),
                cudaError_t::cudaSuccess
            );
            // Double register & overlapping sub-range must fail with AlreadyRegistered
            assert_eq!(
                cudaHostRegister(base_ptr, 4096, CUDA_HOST_REGISTER_DEFAULT),
                cudaError_t::cudaErrorHostMemoryAlreadyRegistered
            );
            assert_eq!(
                cudaHostRegister(host_buf.as_mut_ptr().add(2048).cast(), 4096, 0),
                cudaError_t::cudaErrorHostMemoryAlreadyRegistered
            );
            // Adjacent non-overlapping range succeeds
            let second_ptr = host_buf.as_mut_ptr().add(4096).cast::<c_void>();
            assert_eq!(
                cudaHostRegister(second_ptr, 4096, CUDA_HOST_REGISTER_DEFAULT),
                cudaError_t::cudaSuccess
            );
            // Interior pointer cannot be unregistered
            assert_eq!(
                cudaHostUnregister(host_buf.as_mut_ptr().add(16).cast()),
                cudaError_t::cudaErrorHostMemoryNotRegistered
            );
            assert_eq!(cudaHostUnregister(base_ptr), cudaError_t::cudaSuccess);
            assert_eq!(
                cudaHostUnregister(base_ptr),
                cudaError_t::cudaErrorHostMemoryNotRegistered
            );
            assert_eq!(cudaHostUnregister(second_ptr), cudaError_t::cudaSuccess);
            assert_eq!(
                cudaHostUnregister(ptr::null_mut()),
                cudaError_t::cudaErrorInvalidValue
            );
        }

        // 3. cudaMemcpy2DAsync & cudaMemcpy2D (H2D, D2D, D2H, H2H — both strided & contiguous)
        unsafe {
            let mut stream: cudaStream_t = ptr::null_mut();
            assert_eq!(cudaStreamCreate(&mut stream), cudaError_t::cudaSuccess);

            let width = 37usize;
            let height = 19usize;
            let host_spitch = 48usize;
            let dev_pitch1 = 64usize;
            let dev_pitch2 = 80usize;
            let host_dpitch = 56usize;

            let mut h_src = vec![0xCCu8; host_spitch * height];
            for r in 0..height {
                for c in 0..width {
                    h_src[r * host_spitch + c] = ((r * 41 + c * 7 + 3) & 0xFF) as u8;
                }
            }
            let mut d1: *mut c_void = ptr::null_mut();
            let mut d2: *mut c_void = ptr::null_mut();
            assert_eq!(
                cudaMalloc(&mut d1, dev_pitch1 * height),
                cudaError_t::cudaSuccess
            );
            assert_eq!(
                cudaMalloc(&mut d2, dev_pitch2 * height),
                cudaError_t::cudaSuccess
            );
            assert_eq!(
                cudaMemset(d1, 0x11, dev_pitch1 * height),
                cudaError_t::cudaSuccess
            );
            assert_eq!(
                cudaMemset(d2, 0x22, dev_pitch2 * height),
                cudaError_t::cudaSuccess
            );

            // Strided H2D -> D2D -> D2H -> H2H on non-null stream
            assert_eq!(
                cudaMemcpy2DAsync(
                    d1,
                    dev_pitch1,
                    h_src.as_ptr().cast(),
                    host_spitch,
                    width,
                    height,
                    cudaMemcpyKind::cudaMemcpyHostToDevice,
                    stream
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(
                cudaMemcpy2DAsync(
                    d2,
                    dev_pitch2,
                    d1,
                    dev_pitch1,
                    width,
                    height,
                    cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                    stream
                ),
                cudaError_t::cudaSuccess
            );
            let mut h_dst = vec![0xEEu8; host_dpitch * height];
            assert_eq!(
                cudaMemcpy2DAsync(
                    h_dst.as_mut_ptr().cast(),
                    host_dpitch,
                    d2,
                    dev_pitch2,
                    width,
                    height,
                    cudaMemcpyKind::cudaMemcpyDeviceToHost,
                    stream
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(cudaStreamSynchronize(stream), cudaError_t::cudaSuccess);

            for r in 0..height {
                for c in 0..width {
                    assert_eq!(
                        h_dst[r * host_dpitch + c],
                        h_src[r * host_spitch + c],
                        "2D strided mismatch at ({r},{c})"
                    );
                }
                for c in width..host_dpitch {
                    assert_eq!(
                        h_dst[r * host_dpitch + c],
                        0xEE,
                        "2D padding clobbered at ({r},{c})"
                    );
                }
            }

            // H2H pitched copy + sync cudaMemcpy2D contiguous fast-path
            let mut h_h2h = vec![0x99u8; host_dpitch * height];
            assert_eq!(
                cudaMemcpy2DAsync(
                    h_h2h.as_mut_ptr().cast(),
                    host_dpitch,
                    h_src.as_ptr().cast(),
                    host_spitch,
                    width,
                    height,
                    cudaMemcpyKind::cudaMemcpyHostToHost,
                    stream
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(h_h2h[..width], h_src[..width]);
            assert_eq!(h_h2h[width], 0x99);

            let flat_src: Vec<u8> = (0..(64 * 16)).map(|i| (i & 0xFF) as u8).collect();
            let mut flat_dst = vec![0u8; 64 * 16];
            assert_eq!(
                cudaMemcpy2D(
                    d1,
                    64,
                    flat_src.as_ptr().cast(),
                    64,
                    64,
                    16,
                    cudaMemcpyKind::cudaMemcpyHostToDevice
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(
                cudaMemcpy2D(
                    flat_dst.as_mut_ptr().cast(),
                    64,
                    d1,
                    64,
                    64,
                    16,
                    cudaMemcpyKind::cudaMemcpyDeviceToHost
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(flat_dst, flat_src);

            // Validation errors: width > pitch, invalid direction, invalid stream, zero-size ok
            assert_eq!(
                cudaMemcpy2DAsync(
                    d1,
                    16,
                    h_src.as_ptr().cast(),
                    host_spitch,
                    32,
                    4,
                    cudaMemcpyKind::cudaMemcpyHostToDevice,
                    stream
                ),
                cudaError_t::cudaErrorInvalidPitchValue
            );
            assert_eq!(
                cudaMemcpy2DAsync(
                    d1,
                    dev_pitch1,
                    h_src.as_ptr().cast(),
                    16,
                    32,
                    4,
                    cudaMemcpyKind::cudaMemcpyHostToDevice,
                    stream
                ),
                cudaError_t::cudaErrorInvalidPitchValue
            );
            assert_eq!(
                cudaMemcpy2DAsync(
                    d1,
                    dev_pitch1,
                    h_src.as_ptr().cast(),
                    host_spitch,
                    width,
                    height,
                    cudaMemcpyKind::cudaMemcpyDefault,
                    stream
                ),
                cudaError_t::cudaErrorInvalidMemcpyDirection
            );
            assert_eq!(
                cudaMemcpy2DAsync(
                    d1,
                    dev_pitch1,
                    h_src.as_ptr().cast(),
                    host_spitch,
                    width,
                    height,
                    cudaMemcpyKind::cudaMemcpyHostToDevice,
                    0xBEEFusize as cudaStream_t
                ),
                cudaError_t::cudaErrorInvalidResourceHandle
            );
            assert_eq!(
                cudaMemcpy2DAsync(
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    0,
                    0,
                    0,
                    cudaMemcpyKind::cudaMemcpyHostToDevice,
                    stream
                ),
                cudaError_t::cudaSuccess
            );

            assert_eq!(cudaFree(d2), cudaError_t::cudaSuccess);
            assert_eq!(cudaFree(d1), cudaError_t::cudaSuccess);
            assert_eq!(cudaStreamDestroy(stream), cudaError_t::cudaSuccess);
        }

        // 4. Execution call configuration stack, __cudaRegisterVar, occupancy flags, and honest unsupported checks
        unsafe {
            let grid = dim3 { x: 4, y: 2, z: 1 };
            let block = dim3 { x: 64, y: 1, z: 1 };
            let mut stream: cudaStream_t = ptr::null_mut();
            assert_eq!(cudaStreamCreate(&mut stream), cudaError_t::cudaSuccess);
            assert_eq!(__cudaPushCallConfiguration(grid, block, 1024, stream), 0);
            let mut out_grid = dim3 { x: 0, y: 0, z: 0 };
            let mut out_block = dim3 { x: 0, y: 0, z: 0 };
            let mut out_smem = 0usize;
            let mut out_stream: cudaStream_t = ptr::null_mut();
            assert_eq!(
                __cudaPopCallConfiguration(
                    &mut out_grid,
                    &mut out_block,
                    &mut out_smem,
                    &mut out_stream
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(out_grid, grid);
            assert_eq!(out_block, block);
            assert_eq!(out_smem, 1024);
            assert_eq!(out_stream, stream);
            assert_eq!(
                __cudaPopCallConfiguration(
                    &mut out_grid,
                    &mut out_block,
                    &mut out_smem,
                    &mut out_stream
                ),
                cudaError_t::cudaErrorInvalidValue
            );

            let mut host_sym: i32 = 0;
            let fb_handle = ptr::dangling_mut::<*mut c_void>();
            __cudaRegisterVar(
                fb_handle,
                (&mut host_sym as *mut i32).cast(),
                ptr::null_mut(),
                c"d_const_val".as_ptr(),
                0,
                4,
                1,
                0,
            );

            let mut blocks = 0;
            assert_eq!(
                cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                    &mut blocks,
                    ptr::null(),
                    64,
                    0,
                    CUDA_OCCUPANCY_DISABLE_CACHING_OVERRIDE
                ),
                cudaError_t::cudaSuccess
            );
            assert!(blocks > 0);
            assert_eq!(
                cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                    &mut blocks,
                    ptr::null(),
                    64,
                    0,
                    0x40
                ),
                cudaError_t::cudaErrorInvalidValue
            );

            let mut managed_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                cudaMallocManaged(&mut managed_ptr, 4096, CUDA_MEM_ATTACH_GLOBAL),
                cudaError_t::cudaErrorNotSupported
            );
            let dummy_fn = 0x1000usize as *const c_void;
            assert_eq!(
                cudaLaunchCooperativeKernel(dummy_fn, grid, block, ptr::null_mut(), 0, stream),
                cudaError_t::cudaErrorNotSupported
            );
            let dummy_cfg = 0x1000usize as *const c_void;
            assert_eq!(
                cudaLaunchKernelExC(dummy_cfg, dummy_fn, ptr::null_mut()),
                cudaError_t::cudaErrorNotSupported
            );

            let mut coop_launch = -1;
            assert_eq!(
                cudaDeviceGetAttribute(&mut coop_launch, 95, 0),
                cudaError_t::cudaSuccess
            );
            assert_eq!(coop_launch, 0);
            let mut uva = -1;
            assert_eq!(
                cudaDeviceGetAttribute(&mut uva, 41, 0),
                cudaError_t::cudaSuccess
            );
            assert_eq!(uva, 1);

            let mut can_peer = -1;
            assert_eq!(
                cudaDeviceCanAccessPeer(&mut can_peer, 0, 0),
                cudaError_t::cudaSuccess
            );
            assert_eq!(can_peer, 0);
            assert_eq!(
                cudaDeviceCanAccessPeer(&mut can_peer, 0, 1),
                cudaError_t::cudaErrorInvalidDevice
            );
            assert_eq!(
                cudaDeviceEnablePeerAccess(0, 0),
                cudaError_t::cudaErrorPeerAccessUnsupported
            );
            assert_eq!(
                cudaDeviceEnablePeerAccess(1, 0),
                cudaError_t::cudaErrorInvalidDevice
            );
            assert_eq!(
                cudaMemcpyPeerAsync(ptr::null_mut(), 0, ptr::null(), 1, 16, stream),
                cudaError_t::cudaErrorInvalidDevice
            );
            assert_eq!(
                cudaMemcpyPeerAsync(ptr::null_mut(), 0, ptr::null(), 0, 16, stream),
                cudaError_t::cudaErrorInvalidDevice
            );

            let legacy_stream = std::ptr::without_provenance_mut::<c_void>(1);
            let per_thread_stream = std::ptr::without_provenance_mut::<c_void>(2);
            assert_eq!(
                cudaStreamDestroy(legacy_stream),
                cudaError_t::cudaErrorInvalidResourceHandle
            );
            assert_eq!(
                cudaStreamDestroy(per_thread_stream),
                cudaError_t::cudaErrorInvalidResourceHandle
            );
            let mut d_sentinel: *mut c_void = ptr::null_mut();
            assert_eq!(cudaMalloc(&mut d_sentinel, 64), cudaError_t::cudaSuccess);
            assert_eq!(
                cudaMemsetAsync(d_sentinel, 0x5A, 64, per_thread_stream),
                cudaError_t::cudaSuccess
            );
            let mut h_sentinel = [0u8; 64];
            assert_eq!(
                cudaMemcpyAsync(
                    h_sentinel.as_mut_ptr().cast(),
                    d_sentinel,
                    64,
                    cudaMemcpyKind::cudaMemcpyDeviceToHost,
                    per_thread_stream
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(
                cudaStreamSynchronize(per_thread_stream),
                cudaError_t::cudaSuccess
            );
            assert!(h_sentinel.iter().all(|&b| b == 0x5A));
            assert_eq!(
                cudaStreamBeginCapture(
                    legacy_stream,
                    cudaStreamCaptureMode::cudaStreamCaptureModeGlobal
                ),
                cudaError_t::cudaErrorStreamCaptureUnsupported
            );
            assert_eq!(
                cudaStreamBeginCapture(
                    per_thread_stream,
                    cudaStreamCaptureMode::cudaStreamCaptureModeThreadLocal
                ),
                cudaError_t::cudaSuccess
            );
            assert_eq!(
                cudaMemsetAsync(d_sentinel, 0x77, 64, per_thread_stream),
                cudaError_t::cudaSuccess
            );
            let mut cap_graph: cudaGraph_t = ptr::null_mut();
            assert_eq!(
                cudaStreamEndCapture(per_thread_stream, &mut cap_graph),
                cudaError_t::cudaSuccess
            );
            assert!(!cap_graph.is_null());
            assert_eq!(cudaGraphDestroy(cap_graph), cudaError_t::cudaSuccess);
            assert_eq!(cudaFree(d_sentinel), cudaError_t::cudaSuccess);

            assert_eq!(cudaStreamDestroy(stream), cudaError_t::cudaSuccess);
            assert_eq!(cudaDeviceReset(), cudaError_t::cudaSuccess);
        }
    }
}
