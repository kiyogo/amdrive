//! CUDA Memory Pools & Stream-Ordered Async Allocation (§12).
//!
//! Backed by real `amdrive-cuda` device allocations (`cuMemAlloc_v2` / `cuMemFree_v2`)
//! with per-pool free-list reuse, `release_threshold`, high-water tracking,
//! `cudaMemPoolTrimTo`, and stream validation.
//!
//! Note: Current Milestone A Vulkan submissions are synchronous per operation, so
//! cross-stream ordering is preserved trivially while stream handles and reuse
//! policies are strictly validated and enforced.

use crate::abi::*;
use crate::driver_bridge::*;
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug)]
struct PoolBlock {
    ptr: CUdeviceptr,
    size: u64,
    last_stream: usize,
}

struct MemPool {
    device: c_int,
    is_default: bool,
    destroyed: bool,
    max_size: usize,
    release_threshold: u64,
    reuse_follow_event_dependencies: c_int,
    reuse_allow_opportunistic: c_int,
    reuse_allow_internal_dependencies: c_int,
    reserved_mem_current: u64,
    reserved_mem_high: u64,
    used_mem_current: u64,
    used_mem_high: u64,
    live_allocs: BTreeMap<usize, PoolBlock>,
    free_blocks: Vec<PoolBlock>,
}

impl MemPool {
    fn new(device: c_int, is_default: bool, max_size: usize) -> Self {
        Self {
            device,
            is_default,
            destroyed: false,
            max_size,
            release_threshold: 0,
            reuse_follow_event_dependencies: 1,
            reuse_allow_opportunistic: 1,
            reuse_allow_internal_dependencies: 1,
            reserved_mem_current: 0,
            reserved_mem_high: 0,
            used_mem_current: 0,
            used_mem_high: 0,
            live_allocs: BTreeMap::new(),
            free_blocks: Vec::new(),
        }
    }

    fn trim_to_target(&mut self, min_bytes_to_keep: u64) -> Vec<CUdeviceptr> {
        let target = self.used_mem_current.max(min_bytes_to_keep);
        let mut to_free = Vec::new();
        while self.reserved_mem_current > target && !self.free_blocks.is_empty() {
            // Evict largest or oldest idle block first to drop reserved memory cleanly.
            let block = self.free_blocks.remove(0);
            self.reserved_mem_current = self.reserved_mem_current.saturating_sub(block.size);
            to_free.push(block.ptr);
        }
        to_free
    }
}

struct PoolRegistry {
    next_id: u64,
    pools: BTreeMap<u64, MemPool>,
    default_by_dev: BTreeMap<c_int, u64>,
    current_by_dev: BTreeMap<c_int, u64>,
    ptr_to_pool: BTreeMap<usize, u64>,
}

impl PoolRegistry {
    fn new() -> Self {
        Self {
            next_id: 1,
            pools: BTreeMap::new(),
            default_by_dev: BTreeMap::new(),
            current_by_dev: BTreeMap::new(),
            ptr_to_pool: BTreeMap::new(),
        }
    }

    fn ensure_default_pool(&mut self, device: c_int) -> u64 {
        if let Some(&id) = self.default_by_dev.get(&device) {
            return id;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.pools.insert(id, MemPool::new(device, true, 0));
        self.default_by_dev.insert(device, id);
        self.current_by_dev.entry(device).or_insert(id);
        id
    }

    fn active_pool_for_device(&mut self, device: c_int) -> u64 {
        let def = self.ensure_default_pool(device);
        *self.current_by_dev.get(&device).unwrap_or(&def)
    }
}

static POOLS: OnceLock<Mutex<PoolRegistry>> = OnceLock::new();

fn pools() -> &'static Mutex<PoolRegistry> {
    POOLS.get_or_init(|| Mutex::new(PoolRegistry::new()))
}

fn validate_device_ordinal(device: c_int) -> Result<(), cudaError_t> {
    let mut count: c_int = 0;
    // SAFETY: `count` is a valid stack slot.
    let rc = unsafe { cuDeviceGetCount(&mut count) };
    if rc != CUresult::CUDA_SUCCESS {
        return Err(crate::map_cu(rc));
    }
    if device < 0 || device >= count {
        return Err(crate::record_error(cudaError_t::cudaErrorInvalidDevice));
    }
    Ok(())
}

fn validate_stream_handle(stream: cudaStream_t) -> Result<(), cudaError_t> {
    if stream.is_null() || matches!(stream as usize, 1 | 2) {
        return Ok(());
    }
    let rc = cuStreamQuery(stream);
    if rc == CUresult::CUDA_SUCCESS || rc == CUresult::CUDA_ERROR_NOT_READY {
        Ok(())
    } else {
        Err(crate::map_cu(rc))
    }
}

pub(crate) fn trim_all_pools_to_threshold() {
    let to_free: Vec<CUdeviceptr> = {
        let Ok(mut reg) = pools().lock() else {
            return;
        };
        let mut ptrs = Vec::new();
        for pool in reg.pools.values_mut() {
            if !pool.destroyed && pool.reserved_mem_current > pool.release_threshold {
                let keep = pool.release_threshold;
                ptrs.extend(pool.trim_to_target(keep));
            }
        }
        ptrs
    };
    for ptr in to_free {
        let _ = cuMemFree_v2(ptr);
    }
}

pub(crate) fn reset_pools_for_device(device: c_int) {
    let Ok(mut reg) = pools().lock() else {
        return;
    };
    let dev_pool_ids: Vec<u64> = reg
        .pools
        .iter()
        .filter_map(|(&id, p)| (p.device == device).then_some(id))
        .collect();
    for id in dev_pool_ids {
        if let Some(pool) = reg.pools.remove(&id) {
            for addr in pool.live_allocs.keys() {
                reg.ptr_to_pool.remove(addr);
            }
        }
    }
    reg.default_by_dev.remove(&device);
    reg.current_by_dev.remove(&device);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaDeviceGetDefaultMemPool(
    mem_pool: *mut cudaMemPool_t,
    device: c_int,
) -> cudaError_t {
    if mem_pool.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_runtime_init() {
        return e;
    }
    if let Err(e) = validate_device_ordinal(device) {
        return e;
    }
    let Ok(mut reg) = pools().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let id = reg.ensure_default_pool(device);
    // SAFETY: `mem_pool` was checked non-null.
    unsafe { *mem_pool = id as cudaMemPool_t };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaDeviceGetMemPool(
    mem_pool: *mut cudaMemPool_t,
    device: c_int,
) -> cudaError_t {
    if mem_pool.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_runtime_init() {
        return e;
    }
    if let Err(e) = validate_device_ordinal(device) {
        return e;
    }
    let Ok(mut reg) = pools().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let id = reg.active_pool_for_device(device);
    // SAFETY: `mem_pool` was checked non-null.
    unsafe { *mem_pool = id as cudaMemPool_t };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaDeviceSetMemPool(device: c_int, mem_pool: cudaMemPool_t) -> cudaError_t {
    if mem_pool.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_runtime_init() {
        return e;
    }
    if let Err(e) = validate_device_ordinal(device) {
        return e;
    }
    let pool_id = mem_pool as u64;
    let Ok(mut reg) = pools().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(pool) = reg.pools.get(&pool_id) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    if pool.destroyed || pool.device != device {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    reg.current_by_dev.insert(device, pool_id);
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMemPoolCreate(
    pool_out: *mut cudaMemPool_t,
    pool_props: *const cudaMemPoolProps,
) -> cudaError_t {
    if pool_out.is_null() || pool_props.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_runtime_init() {
        return e;
    }
    // SAFETY: `pool_props` was checked non-null.
    let props = unsafe { *pool_props };
    if props.allocType != CUDA_MEM_ALLOCATION_TYPE_PINNED {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if props.handleTypes != CUDA_MEM_HANDLE_TYPE_NONE {
        return crate::record_error(cudaError_t::cudaErrorNotSupported);
    }
    if !props.win32SecurityAttributes.is_null() || props.usage != 0 {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if props.location.r#type != CUDA_MEM_LOCATION_TYPE_DEVICE {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = validate_device_ordinal(props.location.id) {
        return e;
    }

    let Ok(mut reg) = pools().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let id = reg.next_id;
    reg.next_id += 1;
    reg.pools
        .insert(id, MemPool::new(props.location.id, false, props.maxSize));
    // SAFETY: `pool_out` was checked non-null.
    unsafe { *pool_out = id as cudaMemPool_t };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaMemPoolDestroy(pool: cudaMemPool_t) -> cudaError_t {
    if pool.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    let pool_id = pool as u64;
    let to_free: Vec<CUdeviceptr> = {
        let Ok(mut reg) = pools().lock() else {
            return crate::record_error(cudaError_t::cudaErrorUnknown);
        };
        let Some(p) = reg.pools.get(&pool_id) else {
            return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
        };
        if p.is_default || p.destroyed {
            return crate::record_error(cudaError_t::cudaErrorInvalidValue);
        }
        let dev = p.device;
        let def_id = reg.ensure_default_pool(dev);
        if reg.current_by_dev.get(&dev).copied() == Some(pool_id) {
            reg.current_by_dev.insert(dev, def_id);
        }
        let p_mut = reg.pools.get_mut(&pool_id).expect("pool checked above");
        p_mut.destroyed = true;
        let ptrs = p_mut.trim_to_target(0);
        if p_mut.live_allocs.is_empty() {
            reg.pools.remove(&pool_id);
        }
        ptrs
    };
    for ptr in to_free {
        let _ = cuMemFree_v2(ptr);
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaMemPoolTrimTo(pool: cudaMemPool_t, min_bytes_to_keep: usize) -> cudaError_t {
    if pool.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    let pool_id = pool as u64;
    let to_free: Vec<CUdeviceptr> = {
        let Ok(mut reg) = pools().lock() else {
            return crate::record_error(cudaError_t::cudaErrorUnknown);
        };
        let Some(p) = reg.pools.get_mut(&pool_id) else {
            return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
        };
        if p.destroyed {
            return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
        }
        p.trim_to_target(min_bytes_to_keep as u64)
    };
    for ptr in to_free {
        let _ = cuMemFree_v2(ptr);
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMemPoolGetAttribute(
    pool: cudaMemPool_t,
    attr: cudaMemPoolAttr,
    value: *mut c_void,
) -> cudaError_t {
    if pool.is_null() || value.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_runtime_init() {
        return e;
    }
    let pool_id = pool as u64;
    let Ok(reg) = pools().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(p) = reg.pools.get(&pool_id) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    if p.destroyed {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    }
    // SAFETY: Caller passes pointer to `c_int` (attrs 1..=3) or `u64` (attrs 4..=8) per CUDA ABI.
    unsafe {
        match attr {
            cudaMemPoolAttr::cudaMemPoolReuseFollowEventDependencies => {
                *value.cast::<c_int>() = p.reuse_follow_event_dependencies;
            }
            cudaMemPoolAttr::cudaMemPoolReuseAllowOpportunistic => {
                *value.cast::<c_int>() = p.reuse_allow_opportunistic;
            }
            cudaMemPoolAttr::cudaMemPoolReuseAllowInternalDependencies => {
                *value.cast::<c_int>() = p.reuse_allow_internal_dependencies;
            }
            cudaMemPoolAttr::cudaMemPoolAttrReleaseThreshold => {
                *value.cast::<u64>() = p.release_threshold;
            }
            cudaMemPoolAttr::cudaMemPoolAttrReservedMemCurrent => {
                *value.cast::<u64>() = p.reserved_mem_current;
            }
            cudaMemPoolAttr::cudaMemPoolAttrReservedMemHigh => {
                *value.cast::<u64>() = p.reserved_mem_high;
            }
            cudaMemPoolAttr::cudaMemPoolAttrUsedMemCurrent => {
                *value.cast::<u64>() = p.used_mem_current;
            }
            cudaMemPoolAttr::cudaMemPoolAttrUsedMemHigh => {
                *value.cast::<u64>() = p.used_mem_high;
            }
        }
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMemPoolSetAttribute(
    pool: cudaMemPool_t,
    attr: cudaMemPoolAttr,
    value: *mut c_void,
) -> cudaError_t {
    if pool.is_null() || value.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_runtime_init() {
        return e;
    }
    let pool_id = pool as u64;
    let Ok(mut reg) = pools().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(p) = reg.pools.get_mut(&pool_id) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    if p.destroyed {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    }
    // SAFETY: Caller passes pointer to `c_int` (attrs 1..=3) or `u64` (attrs 4..=8) per CUDA ABI.
    unsafe {
        match attr {
            cudaMemPoolAttr::cudaMemPoolReuseFollowEventDependencies => {
                p.reuse_follow_event_dependencies = i32::from(*value.cast::<c_int>() != 0);
            }
            cudaMemPoolAttr::cudaMemPoolReuseAllowOpportunistic => {
                p.reuse_allow_opportunistic = i32::from(*value.cast::<c_int>() != 0);
            }
            cudaMemPoolAttr::cudaMemPoolReuseAllowInternalDependencies => {
                p.reuse_allow_internal_dependencies = i32::from(*value.cast::<c_int>() != 0);
            }
            cudaMemPoolAttr::cudaMemPoolAttrReleaseThreshold => {
                p.release_threshold = *value.cast::<u64>();
            }
            cudaMemPoolAttr::cudaMemPoolAttrReservedMemHigh => {
                let v = *value.cast::<u64>();
                if v != 0 {
                    return crate::record_error(cudaError_t::cudaErrorInvalidValue);
                }
                p.reserved_mem_high = p.reserved_mem_current;
            }
            cudaMemPoolAttr::cudaMemPoolAttrUsedMemHigh => {
                let v = *value.cast::<u64>();
                if v != 0 {
                    return crate::record_error(cudaError_t::cudaErrorInvalidValue);
                }
                p.used_mem_high = p.used_mem_current;
            }
            cudaMemPoolAttr::cudaMemPoolAttrReservedMemCurrent
            | cudaMemPoolAttr::cudaMemPoolAttrUsedMemCurrent => {
                return crate::record_error(cudaError_t::cudaErrorInvalidValue);
            }
        }
    }
    cudaError_t::cudaSuccess
}

unsafe fn alloc_from_pool_impl(
    dev_ptr: *mut *mut c_void,
    size: usize,
    explicit_pool: Option<cudaMemPool_t>,
    stream: cudaStream_t,
) -> cudaError_t {
    if dev_ptr.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    if crate::graph::invalidate_capture_if_active(stream) {
        return crate::record_error(cudaError_t::cudaErrorStreamCaptureUnsupported);
    }
    if let Err(e) = validate_stream_handle(stream) {
        return e;
    }
    if size == 0 {
        // SAFETY: `dev_ptr` was checked non-null.
        unsafe { *dev_ptr = std::ptr::null_mut() };
        return cudaError_t::cudaSuccess;
    }

    let Some(aligned) = size.checked_add(4095).map(|v| (v & !4095) as u64) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    };
    let stream_key = stream as usize;
    let cur_dev = crate::state()
        .lock()
        .map(|st| st.current_device)
        .unwrap_or(0);

    // 1. Try reusing an existing free block from the target pool.
    let (pool_id, evicted_ptrs, reuse_res) = {
        let Ok(mut reg) = pools().lock() else {
            return crate::record_error(cudaError_t::cudaErrorUnknown);
        };
        let pid = match explicit_pool {
            Some(p) if !p.is_null() => p as u64,
            Some(_) => return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle),
            None => reg.active_pool_for_device(cur_dev),
        };
        let Some(p) = reg.pools.get_mut(&pid) else {
            return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
        };
        if p.destroyed {
            return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
        }

        let best_idx = p
            .free_blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                if b.size < aligned {
                    return false;
                }
                if b.last_stream == stream_key {
                    return true;
                }
                p.reuse_allow_opportunistic != 0
                    || p.reuse_follow_event_dependencies != 0
                    || p.reuse_allow_internal_dependencies != 0
            })
            .min_by_key(|(_, b)| b.size)
            .map(|(i, _)| i);

        if let Some(idx) = best_idx {
            let mut block = p.free_blocks.swap_remove(idx);
            let prev_stream = block.last_stream;
            block.last_stream = stream_key;
            p.used_mem_current = p.used_mem_current.saturating_add(block.size);
            if p.used_mem_current > p.used_mem_high {
                p.used_mem_high = p.used_mem_current;
            }
            p.live_allocs.insert(block.ptr as usize, block);
            reg.ptr_to_pool.insert(block.ptr as usize, pid);
            (pid, Vec::new(), Ok(Some((block.ptr, prev_stream))))
        } else if p.max_size > 0
            && p.reserved_mem_current.saturating_add(aligned) > p.max_size as u64
        {
            let needed_cap = (p.max_size as u64).saturating_sub(aligned);
            let evicted = p.trim_to_target(needed_cap);
            if p.reserved_mem_current.saturating_add(aligned) > p.max_size as u64 {
                (pid, evicted, Err(()))
            } else {
                (pid, evicted, Ok(None))
            }
        } else {
            (pid, Vec::new(), Ok(None))
        }
    };

    for ptr in evicted_ptrs {
        let _ = cuMemFree_v2(ptr);
    }

    match reuse_res {
        Ok(Some((ptr, prev_stream))) => {
            if prev_stream != stream_key {
                let _ = cuCtxSynchronize();
            }
            // SAFETY: `dev_ptr` was checked non-null.
            unsafe { *dev_ptr = ptr as *mut c_void };
            return cudaError_t::cudaSuccess;
        }
        Err(()) => {
            return crate::record_error(cudaError_t::cudaErrorMemoryAllocation);
        }
        Ok(None) => {}
    }

    // 2. Allocate a fresh GPU buffer from the driver; on OOM, flush cached pool blocks and retry.
    let mut new_dptr: CUdeviceptr = 0;
    // SAFETY: `new_dptr` is a valid stack slot.
    let mut rc = unsafe { cuMemAlloc_v2(&mut new_dptr, aligned as usize) };
    if rc == CUresult::CUDA_ERROR_OUT_OF_MEMORY {
        let flushed: Vec<CUdeviceptr> = pools()
            .lock()
            .ok()
            .and_then(|mut reg| reg.pools.get_mut(&pool_id).map(|p| p.trim_to_target(0)))
            .unwrap_or_default();
        for ptr in flushed {
            let _ = cuMemFree_v2(ptr);
        }
        // SAFETY: `new_dptr` is a valid stack slot.
        rc = unsafe { cuMemAlloc_v2(&mut new_dptr, aligned as usize) };
    }
    if rc != CUresult::CUDA_SUCCESS {
        return crate::map_cu(rc);
    }

    {
        let Ok(mut reg) = pools().lock() else {
            let _ = cuMemFree_v2(new_dptr);
            return crate::record_error(cudaError_t::cudaErrorUnknown);
        };
        let Some(p) = reg.pools.get_mut(&pool_id) else {
            let _ = cuMemFree_v2(new_dptr);
            return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
        };
        if p.max_size > 0 && p.reserved_mem_current.saturating_add(aligned) > p.max_size as u64 {
            let _ = cuMemFree_v2(new_dptr);
            return crate::record_error(cudaError_t::cudaErrorMemoryAllocation);
        }
        p.reserved_mem_current = p.reserved_mem_current.saturating_add(aligned);
        if p.reserved_mem_current > p.reserved_mem_high {
            p.reserved_mem_high = p.reserved_mem_current;
        }
        p.used_mem_current = p.used_mem_current.saturating_add(aligned);
        if p.used_mem_current > p.used_mem_high {
            p.used_mem_high = p.used_mem_current;
        }
        p.live_allocs.insert(
            new_dptr as usize,
            PoolBlock {
                ptr: new_dptr,
                size: aligned,
                last_stream: stream_key,
            },
        );
        reg.ptr_to_pool.insert(new_dptr as usize, pool_id);
    }

    // SAFETY: `dev_ptr` was checked non-null.
    unsafe { *dev_ptr = new_dptr as *mut c_void };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMallocAsync(
    dev_ptr: *mut *mut c_void,
    size: usize,
    h_stream: cudaStream_t,
) -> cudaError_t {
    // SAFETY: Caller pointer contract forwarded directly.
    unsafe { alloc_from_pool_impl(dev_ptr, size, None, h_stream) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaMallocFromPoolAsync(
    dev_ptr: *mut *mut c_void,
    size: usize,
    pool: cudaMemPool_t,
    stream: cudaStream_t,
) -> cudaError_t {
    if pool.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    }
    // SAFETY: Caller pointer contract forwarded directly.
    unsafe { alloc_from_pool_impl(dev_ptr, size, Some(pool), stream) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaFreeAsync(dev_ptr: *mut c_void, h_stream: cudaStream_t) -> cudaError_t {
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    if crate::graph::invalidate_capture_if_active(h_stream) {
        return crate::record_error(cudaError_t::cudaErrorStreamCaptureUnsupported);
    }
    if let Err(e) = validate_stream_handle(h_stream) {
        return e;
    }
    if dev_ptr.is_null() {
        return cudaError_t::cudaSuccess;
    }

    let addr = dev_ptr as usize;
    let stream_key = h_stream as usize;
    enum Action {
        Cached,
        FreeDriver(CUdeviceptr),
        NotInPool,
    }
    let action = {
        let Ok(mut reg) = pools().lock() else {
            return crate::record_error(cudaError_t::cudaErrorUnknown);
        };
        if let Some(pid) = reg.ptr_to_pool.remove(&addr) {
            if let Some(p) = reg.pools.get_mut(&pid) {
                if let Some(mut block) = p.live_allocs.remove(&addr) {
                    p.used_mem_current = p.used_mem_current.saturating_sub(block.size);
                    if p.destroyed {
                        p.reserved_mem_current = p.reserved_mem_current.saturating_sub(block.size);
                        let ptr = block.ptr;
                        if p.live_allocs.is_empty() && p.free_blocks.is_empty() {
                            reg.pools.remove(&pid);
                        }
                        Action::FreeDriver(ptr)
                    } else {
                        block.last_stream = stream_key;
                        p.free_blocks.push(block);
                        Action::Cached
                    }
                } else {
                    Action::NotInPool
                }
            } else {
                Action::NotInPool
            }
        } else {
            Action::NotInPool
        }
    };

    match action {
        Action::Cached => cudaError_t::cudaSuccess,
        Action::FreeDriver(ptr) => crate::map_cu(cuMemFree_v2(ptr)),
        Action::NotInPool => crate::map_cu(cuMemFree_v2(dev_ptr as CUdeviceptr)),
    }
}
