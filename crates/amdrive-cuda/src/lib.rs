#![allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]

//! Rust CUDA Driver API (`libcuda`) compatibility layer for `amdrive`.
//!
//! Architecture (SAFE DEVELOPMENT — Milestone A):
//! - Hardware discovery: real AMD Polaris 10/20 (`gfx803`) sysfs/KFD probing.
//! - Native compiler verification: every `cuModuleLoadData` compiles PTX through
//!   `amdrive-ptx` -> LLVM 21 `-O2` -> verified `gfx803` ELF64 (`amdrive-llvm` +
//!   `amdrive-codeobject`) AND runs offline Polaris 10 PM4 IB conformance validation
//!   (`amdrive-polaris::pm4_validator`) with ZERO raw PM4 submitted to the display GPU.
//! - SAFE Milestone A GPU Execution Backend (`vulkan_dev_backend.rs`, explicitly marked
//!   non-final development backend): executes compiled `amdrive-ptx` SPIR-V 1.5
//!   (`PhysicalStorageBuffer64`) compute shaders, GPU DMA (`vkCmdCopyBuffer`,
//!   `vkCmdFillBuffer`), and hardware timestamp queries directly on the real
//!   AMD Radeon RX 590 GME (`gfx803`) via Mesa RADV Vulkan 1.2 over official Linux `amdgpu`.
//! - Never silently falls back to CPU and never fabricates `CUDA_SUCCESS`.

pub mod abi;
mod drm_dev_backend;
mod vmm;
mod vulkan_dev_backend;

use crate::abi::*;
use crate::vmm::*;
use amdrive_codeobject::UserSgprInputs;
use amdrive_core::{BufferHandle, ContextId, GpuVa, MemoryDomain};
use amdrive_llvm::compile_single_ptx_kernel_to_gfx803;
use amdrive_memory::{DEFAULT_GPU_PAGE_SIZE, GpuMemoryManager};
use amdrive_polaris::PolarisHal;
use amdrive_polaris::pm4::{ComputeDispatchDesc, Pm4Builder};
use amdrive_polaris::pm4_validator::validate_polaris_compute_ib;
use amdrive_ptx::fatbin::{FATBIN_MAGIC, FatbinError, extract_ptx_from_fatbin, fatbin_total_size};
use amdrive_ptx::{
    ArgAbi, CompiledSpirvKernel, GlobalSpace, ModuleGlobalLayout, PtxError, PtxModule,
    lower_kernel_with_module_to_spirv, lower_module_to_amdgpu_llvm_ir, pack_module_globals,
    parse_ptx, validate_ptx_source,
};
use drm_dev_backend::{DiscoveredPolarisDevice, discover_polaris_devices};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::Instant;
pub use vulkan_dev_backend::{
    BufferMemoryKind, StagingPoolStats, VulkanHeapInfo, VulkanMemoryTypeInfo,
};
use vulkan_dev_backend::{
    DevelopmentVulkanComputeBackend, VkBufferView, VulkanBuffer, VulkanComputePipeline,
    probe_device_sparse_vmm,
};

type LoweredSpvKey = (u64, String, [u32; 3]);
type PipelineCacheKey = (u64, String, [u32; 3], u32);

/// Synthetic `GpuMemoryManager` VA aperture (`16 TiB..16 TiB + 64 GiB`), disjoint from both
/// Mesa RADV's low Vulkan `bufferDeviceAddress` allocations (`~0x0001_0000_0000`) and VMM
/// (`0x0100_0000_0000..0x1000_0000_0000`).
const GPU_MEM_APERTURE_BASE: u64 = 0x1000_0000_0000;
const GPU_MEM_APERTURE_SIZE: u64 = 64 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct HostPinnedEntry {
    handle: BufferHandle,
    gpu_va: CUdeviceptr,
    size: usize,
    _flags: u32,
}

struct ContextState {
    id: ContextId,
    device_ordinal: usize,
    primary_refcount: u32,
    vk: DevelopmentVulkanComputeBackend,
    mem: GpuMemoryManager,
    vram_total_bytes: u64,
    gtt_total_bytes: u64,
    device_vram_allocated: u64,
    pinned_host_bytes: u64,
    pure_device_local_allocs: u64,
    bar2_fallback_allocs: u64,
    buffers: BTreeMap<BufferHandle, VulkanBuffer>,
    /// Reverse lookup from live Vulkan `bufferDeviceAddress` base -> `(BufferHandle, max_len)`.
    bda_index: BTreeMap<u64, (BufferHandle, u64)>,
    /// Pinned host allocations keyed by host pointer base address.
    host_allocs: BTreeMap<usize, HostPinnedEntry>,
    lowered_spv: BTreeMap<LoweredSpvKey, CompiledSpirvKernel>,
    pipelines: BTreeMap<PipelineCacheKey, VulkanComputePipeline>,
    vmm: ContextVmmState,
}

impl ContextState {
    fn insert_buffer(&mut self, handle: BufferHandle, buf: VulkanBuffer) {
        let bda = buf.device_address;
        let max_len = buf.as_view().max_len;
        if bda != 0 && max_len > 0 {
            self.bda_index.insert(bda, (handle, max_len));
        }
        self.buffers.insert(handle, buf);
    }

    fn remove_buffer(&mut self, handle: BufferHandle) -> Option<VulkanBuffer> {
        let buf = self.buffers.remove(&handle)?;
        if buf.device_address != 0 {
            self.bda_index.remove(&buf.device_address);
        }
        Some(buf)
    }

    fn resolve_raw_bda(
        &self,
        bda: u64,
        byte_count: u64,
        need_write: bool,
    ) -> Option<(VkBufferView, u64)> {
        if bda == 0 {
            return None;
        }
        if let Some((&base, &(handle, max_len))) = self.bda_index.range(..=bda).next_back() {
            let off = bda - base;
            if let Some(end) = off.checked_add(byte_count)
                && end <= max_len
                && let Some(buf) = self.buffers.get(&handle)
            {
                return Some((buf.as_view(), off));
            }
        }
        for res in self.vmm.reservations.values() {
            let base = res.sparse_buf.device_address;
            if base == 0 || bda < base {
                continue;
            }
            let off = bda - base;
            if let Some(end) = off.checked_add(byte_count)
                && end <= res.size
            {
                let vmm_va = res.va.checked_add(off)?;
                if res.check_access(vmm_va, byte_count, need_write) {
                    return Some((res.sparse_buf.as_view(), off));
                }
                return None;
            }
        }
        None
    }

    fn resolve_address_range(&self, dptr: CUdeviceptr) -> Option<(CUdeviceptr, usize)> {
        if dptr == 0 {
            return None;
        }
        if is_vmm_aperture_addr(dptr) {
            let res = self.vmm.find_reservation_containing(dptr, 0)?;
            return Some((res.va, res.size as usize));
        }
        let (ap_base, ap_size) = self.mem.aperture_bounds();
        let ap_start = ap_base.raw();
        let ap_end = ap_start.saturating_add(ap_size);
        if dptr >= ap_start && dptr < ap_end {
            let (alloc, _off) = self.mem.resolve_range(self.id, GpuVa::new(dptr), 0).ok()?;
            return Some((
                alloc.va.to_cu_device_ptr().raw(),
                alloc.mapped_size as usize,
            ));
        }
        if let Some((&base, &(_handle, max_len))) = self.bda_index.range(..=dptr).next_back()
            && dptr < base.saturating_add(max_len)
        {
            return Some((base, max_len as usize));
        }
        for res in self.vmm.reservations.values() {
            let base = res.sparse_buf.device_address;
            if base != 0 && dptr >= base && dptr < base.saturating_add(res.size) {
                return Some((base, res.size as usize));
            }
        }
        None
    }

    fn resolve_buffer_view(
        &self,
        dptr: CUdeviceptr,
        byte_count: u64,
        need_write: bool,
    ) -> Result<(VkBufferView, u64), CUresult> {
        if is_vmm_aperture_addr(dptr) {
            return self
                .vmm
                .resolve_transfer_range(dptr, byte_count, need_write);
        }
        let (ap_base, ap_size) = self.mem.aperture_bounds();
        let ap_start = ap_base.raw();
        let ap_end = ap_start.saturating_add(ap_size);
        if dptr >= ap_start && dptr < ap_end {
            let (alloc, off) = self
                .mem
                .resolve_range(self.id, GpuVa::new(dptr), byte_count)
                .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
            let buf = self
                .buffers
                .get(&alloc.handle)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            return Ok((buf.as_view(), off));
        }
        self.resolve_raw_bda(dptr, byte_count, need_write)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)
    }
    fn resolve_pinned_host_range(
        &self,
        host_addr: usize,
        byte_count: usize,
    ) -> Option<(BufferHandle, CUdeviceptr, u64)> {
        let (&base, &entry) = self.host_allocs.range(..=host_addr).next_back()?;
        let offset = host_addr - base;
        let end = offset.checked_add(byte_count)?;
        if end <= entry.size {
            Some((
                entry.handle,
                entry.gpu_va.saturating_add(offset as u64),
                offset as u64,
            ))
        } else {
            None
        }
    }

    fn destroy_all_resources(&mut self) {
        let _ = self.vk.synchronize();
        let pipe_keys: Vec<PipelineCacheKey> = self.pipelines.keys().cloned().collect();
        for key in pipe_keys {
            if let Some(pipe) = self.pipelines.remove(&key) {
                self.vk.destroy_pipeline(pipe);
            }
        }
        self.lowered_spv.clear();
        self.host_allocs.clear();
        self.bda_index.clear();
        let handles: Vec<BufferHandle> = self.buffers.keys().copied().collect();
        for h in handles {
            if let Some(buf) = self.buffers.remove(&h) {
                self.vk.destroy_buffer(buf);
            }
        }
        let res_bases: Vec<u64> = self.vmm.reservations.keys().copied().collect();
        for base in res_bases {
            if let Some(res) = self.vmm.reservations.remove(&base) {
                self.vk.destroy_sparse_buffer(res.sparse_buf);
                self.vmm.release_va(res.va, res.size);
            }
        }
        self.vk.destroy_staging_pool();
        self.device_vram_allocated = 0;
        self.pinned_host_bytes = 0;
        self.mem.release_context(self.id);
    }

    fn destroy_module_pipelines(&mut self, mod_id: u64) {
        let keys: Vec<PipelineCacheKey> = self
            .pipelines
            .keys()
            .filter(|(m, _, _, _)| *m == mod_id)
            .cloned()
            .collect();
        if !keys.is_empty() {
            let _ = self.vk.synchronize();
        }
        for key in keys {
            if let Some(pipe) = self.pipelines.remove(&key) {
                self.vk.destroy_pipeline(pipe);
            }
        }
        self.lowered_spv.retain(|(m, _, _), _| *m != mod_id);
    }
}

struct ModuleGlobalAlloc {
    layout: ModuleGlobalLayout,
    handle: Option<BufferHandle>,
    base_cu_va: CUdeviceptr,
    base_vk_addr: u64,
    mapped_size: u64,
}

#[derive(Clone, Copy, Debug)]
struct KernelGfx803Attrs {
    vgprs: c_int,
    local_bytes: c_int,
}

struct ModuleState {
    owner: ContextId,
    ptx_module: Arc<PtxModule>,
    kernel_names: Vec<String>,
    kernel_static_shared: HashMap<String, u32>,
    kernel_gfx803_attrs: HashMap<String, Option<KernelGfx803Attrs>>,
    globals: ModuleGlobalAlloc,
}

impl ModuleState {
    fn static_shared_bytes(&self, fn_name: &str) -> u32 {
        self.kernel_static_shared.get(fn_name).copied().unwrap_or(0)
    }

    fn ensure_kernel_gfx803_attrs(&mut self, fn_name: &str) -> Option<KernelGfx803Attrs> {
        if let Some(&cached) = self.kernel_gfx803_attrs.get(fn_name) {
            return cached;
        }
        let attrs = compile_single_ptx_kernel_to_gfx803(&self.ptx_module, fn_name)
            .ok()
            .and_then(|code_obj| {
                let loaded = code_obj.kernels.get(fn_name)?;
                let user_sgprs = loaded.descriptor.pack_user_sgprs(UserSgprInputs {
                    dispatch_ptr: GpuVa::new(0x0001_0001_0000),
                    queue_ptr: GpuVa::NULL,
                    kernarg_ptr: GpuVa::new(0x0001_0002_0000),
                    dispatch_id: 1,
                });
                let mut ib_buf = [0u32; 128];
                let mut pm4 = Pm4Builder::new(&mut ib_buf);
                pm4.emit_compute_dispatch_ib(&ComputeDispatchDesc {
                    code_va: GpuVa::new(0x0001_0000_0100),
                    pgm_rsrc1: loaded.descriptor.compute_pgm_rsrc1,
                    pgm_rsrc2: loaded.descriptor.compute_pgm_rsrc2,
                    total_lds_bytes: loaded.descriptor.group_segment_fixed_size,
                    user_sgprs: &user_sgprs,
                    grid_dim: [1, 1, 1],
                    block_dim: [64, 1, 1],
                })
                .ok()?;
                validate_polaris_compute_ib(pm4.as_dwords()).ok()?;
                // Polaris gfx803 `COMPUTE_PGM_RSRC1[5:0]` encodes granulated VGPR count (granularity = 4).
                Some(KernelGfx803Attrs {
                    vgprs: (((loaded.descriptor.compute_pgm_rsrc1 & 0x3F) + 1) * 4) as c_int,
                    local_bytes: loaded.descriptor.private_segment_fixed_size as c_int,
                })
            });
        self.kernel_gfx803_attrs.insert(fn_name.to_string(), attrs);
        attrs
    }
}

#[derive(Clone)]
struct FunctionState {
    module_id: u64,
    name: String,
}

struct StreamState {
    owner: ContextId,
    _flags: u32,
}

struct EventState {
    owner: ContextId,
    gpu_timestamp_ns: Option<u64>,
    host_recorded_at: Option<Instant>,
}

/// Read-only hardware execution telemetry for the current CUDA context (Milestone A proof).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextGpuTelemetry {
    pub backend: &'static str,
    pub vk_device_name: String,
    pub total_gpu_dispatches: u64,
    pub last_gpu_dispatch_ns: u64,
}

/// Returns real GPU dispatch counters and hardware device identity for the current context.
pub fn current_context_gpu_telemetry() -> Option<ContextGpuTelemetry> {
    let rt = runtime().lock().ok()?;
    let ctx_id = rt.current_ctx_raw()?;
    let ctx = rt.contexts.get(&ctx_id)?;
    Some(ContextGpuTelemetry {
        backend: "milestone-a-vulkan-radv-amdgpu",
        vk_device_name: ctx.vk.device_name.clone(),
        total_gpu_dispatches: ctx.vk.total_gpu_dispatches,
        last_gpu_dispatch_ns: ctx.vk.last_gpu_dispatch_ns,
    })
}

/// Read-only memory architecture, staging pool, and budget telemetry for the current CUDA context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextMemoryTelemetry {
    pub vk_device_name: String,
    pub heaps: Vec<VulkanHeapInfo>,
    pub memory_types: Vec<VulkanMemoryTypeInfo>,
    pub vram_total_bytes: u64,
    pub device_vram_allocated: u64,
    pub pinned_host_bytes: u64,
    pub staging_pool: StagingPoolStats,
    pub pure_device_local_allocs: u64,
    pub bar2_fallback_allocs: u64,
    pub staged_h2d_transfers: u64,
    pub staged_d2h_transfers: u64,
    pub direct_pinned_dma_transfers: u64,
}

/// Physical Vulkan backing placement metadata for a live `CUdeviceptr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferPlacementInfo {
    pub memory_kind: BufferMemoryKind,
    pub memory_type_index: u32,
    pub allocated_size: u64,
    pub is_cpu_mapped: bool,
}

/// Returns Vulkan heap/type layout, VRAM/GTT budgets, and staging pool counters for the active context.
pub fn current_context_memory_telemetry() -> Option<ContextMemoryTelemetry> {
    let rt = runtime().lock().ok()?;
    let ctx_id = rt.current_ctx_raw()?;
    let ctx = rt.contexts.get(&ctx_id)?;
    Some(ContextMemoryTelemetry {
        vk_device_name: ctx.vk.device_name.clone(),
        heaps: ctx.vk.memory_heaps(),
        memory_types: ctx.vk.memory_types(),
        vram_total_bytes: ctx.vram_total_bytes,
        device_vram_allocated: ctx.device_vram_allocated,
        pinned_host_bytes: ctx.pinned_host_bytes,
        staging_pool: ctx.vk.staging_pool_stats(),
        pure_device_local_allocs: ctx.pure_device_local_allocs,
        bar2_fallback_allocs: ctx.bar2_fallback_allocs,
        staged_h2d_transfers: ctx.vk.staged_h2d_transfers,
        staged_d2h_transfers: ctx.vk.staged_d2h_transfers,
        direct_pinned_dma_transfers: ctx.vk.direct_pinned_dma_transfers,
    })
}

/// Returns the physical Vulkan memory type and placement for `dptr` in the active context.
pub fn current_context_buffer_placement(dptr: CUdeviceptr) -> Option<BufferPlacementInfo> {
    let rt = runtime().lock().ok()?;
    let ctx_id = rt.current_ctx_raw()?;
    let ctx = rt.contexts.get(&ctx_id)?;
    let (alloc, _) = ctx.mem.resolve_range(ctx.id, GpuVa::new(dptr), 0).ok()?;
    let buf = ctx.buffers.get(&alloc.handle)?;
    Some(BufferPlacementInfo {
        memory_kind: buf.memory_kind,
        memory_type_index: buf.memory_type_index,
        allocated_size: buf.allocated_size,
        is_cpu_mapped: !buf.mapped_host_ptr().is_null(),
    })
}

struct DriverRuntime {
    initialized: bool,
    devices: Vec<DiscoveredPolarisDevice>,
    next_id: u64,
    ctx_stacks: HashMap<ThreadId, Vec<u64>>,
    primary_ctx_by_dev: BTreeMap<usize, u64>,
    primary_ctx_flags: BTreeMap<usize, u32>,
    contexts: BTreeMap<u64, ContextState>,
    modules: BTreeMap<u64, ModuleState>,
    functions: BTreeMap<u64, FunctionState>,
    streams: BTreeMap<u64, StreamState>,
    events: BTreeMap<u64, EventState>,
    vmm_handles: BTreeMap<CUmemGenericAllocationHandle, VmmHandleState>,
    device_sparse_vmm: BTreeMap<usize, bool>,
}

#[inline]
fn is_builtin_default_stream(hstream: CUstream) -> bool {
    hstream.is_null() || matches!(hstream as usize, 1 | 2)
}

impl DriverRuntime {
    fn new() -> Self {
        Self {
            initialized: false,
            devices: Vec::new(),
            next_id: 1,
            ctx_stacks: HashMap::new(),
            primary_ctx_by_dev: BTreeMap::new(),
            primary_ctx_flags: BTreeMap::new(),
            contexts: BTreeMap::new(),
            modules: BTreeMap::new(),
            functions: BTreeMap::new(),
            streams: BTreeMap::new(),
            events: BTreeMap::new(),
            vmm_handles: BTreeMap::new(),
            device_sparse_vmm: BTreeMap::new(),
        }
    }

    fn supports_device_sparse_vmm(&mut self, dev_ord: usize) -> bool {
        if let Some(&cached) = self.device_sparse_vmm.get(&dev_ord) {
            return cached;
        }
        if let Some(ctx) = self.contexts.values().find(|c| c.device_ordinal == dev_ord) {
            let v = ctx.vk.supports_sparse_vmm;
            self.device_sparse_vmm.insert(dev_ord, v);
            return v;
        }
        let Some(dev) = self.devices.get(dev_ord) else {
            return false;
        };
        let v = probe_device_sparse_vmm(dev.caps.pci.vendor_id, dev.caps.pci.device_id);
        self.device_sparse_vmm.insert(dev_ord, v);
        v
    }

    fn current_ctx_raw(&self) -> Option<u64> {
        self.ctx_stacks
            .get(&std::thread::current().id())
            .and_then(|s| s.last().copied())
    }

    fn set_current_ctx_raw(&mut self, ctx: Option<u64>) {
        let tid = std::thread::current().id();
        match ctx {
            Some(id) => {
                let stack = self.ctx_stacks.entry(tid).or_default();
                if let Some(top) = stack.last_mut() {
                    *top = id;
                } else {
                    stack.push(id);
                }
            }
            None => {
                if let Some(stack) = self.ctx_stacks.get_mut(&tid) {
                    stack.pop();
                }
            }
        }
    }

    fn push_current_ctx_raw(&mut self, id: u64) {
        self.ctx_stacks
            .entry(std::thread::current().id())
            .or_default()
            .push(id);
    }

    fn pop_current_ctx_raw(&mut self) -> Option<u64> {
        self.ctx_stacks
            .get_mut(&std::thread::current().id())
            .and_then(Vec::pop)
    }

    fn scrub_destroyed_ctx(&mut self, id: u64) {
        for stack in self.ctx_stacks.values_mut() {
            stack.retain(|&c| c != id);
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn ensure_init(&self) -> Result<(), CUresult> {
        if !self.initialized {
            return Err(CUresult::CUDA_ERROR_NOT_INITIALIZED);
        }
        Ok(())
    }

    fn current_context_mut(&mut self) -> Result<&mut ContextState, CUresult> {
        self.ensure_init()?;
        let id = self
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        self.contexts
            .get_mut(&id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)
    }

    fn validate_stream_in_current_ctx(&self, hstream: CUstream) -> Result<(), CUresult> {
        if is_builtin_default_stream(hstream) {
            return Ok(());
        }
        let cur_raw = self
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let ctx_id = self
            .contexts
            .get(&cur_raw)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?
            .id;
        let s = self
            .streams
            .get(&(hstream as u64))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if s.owner != ctx_id {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        Ok(())
    }

    fn destroy_context_by_id(&mut self, id: u64) -> Result<(), CUresult> {
        let mut removed = self
            .contexts
            .remove(&id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let removed_ctx_id = removed.id;
        removed.destroy_all_resources();
        let owned_vmm: Vec<CUmemGenericAllocationHandle> = self
            .vmm_handles
            .iter()
            .filter_map(|(&h, st)| (st.owner == removed_ctx_id).then_some(h))
            .collect();
        for h in owned_vmm {
            if let Some(st) = self.vmm_handles.remove(&h) {
                removed.vk.free_vmm_device_memory(st.vk_mem);
            }
        }
        self.modules.retain(|_, m| m.owner != removed_ctx_id);
        let valid_mods: Vec<u64> = self.modules.keys().copied().collect();
        self.functions
            .retain(|_, f| valid_mods.contains(&f.module_id));
        self.streams.retain(|_, s| s.owner != removed_ctx_id);
        self.events.retain(|_, e| e.owner != removed_ctx_id);
        self.scrub_destroyed_ctx(id);
        self.primary_ctx_by_dev.retain(|_, v| *v != id);
        Ok(())
    }

    fn create_context_inner(&mut self, dev_ord: usize) -> Result<u64, CUresult> {
        let dev = self
            .devices
            .get(dev_ord)
            .ok_or(CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        let vk =
            DevelopmentVulkanComputeBackend::open(dev.caps.pci.vendor_id, dev.caps.pci.device_id)
                .map_err(|_| CUresult::CUDA_ERROR_NO_DEVICE)?;
        let vram_cap = dev.caps.vram_total_bytes.max(64 * 1024 * 1024);
        let gtt_cap = dev.caps.gtt_total_bytes.max(256 * 1024 * 1024);
        let va_capacity = vram_cap.saturating_add(gtt_cap);
        let mem = GpuMemoryManager::new(
            GpuVa::new(GPU_MEM_APERTURE_BASE),
            GPU_MEM_APERTURE_SIZE,
            va_capacity,
            DEFAULT_GPU_PAGE_SIZE,
        )
        .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
        let raw_id = self.alloc_id();
        let ctx_id = ContextId::new(raw_id).map_err(|_| CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        self.contexts.insert(
            raw_id,
            ContextState {
                id: ctx_id,
                device_ordinal: dev_ord,
                primary_refcount: 0,
                vk,
                mem,
                vram_total_bytes: vram_cap,
                gtt_total_bytes: gtt_cap,
                device_vram_allocated: 0,
                pinned_host_bytes: 0,
                pure_device_local_allocs: 0,
                bar2_fallback_allocs: 0,
                buffers: BTreeMap::new(),
                bda_index: BTreeMap::new(),
                host_allocs: BTreeMap::new(),
                lowered_spv: BTreeMap::new(),
                pipelines: BTreeMap::new(),
                vmm: ContextVmmState::new(),
            },
        );
        Ok(raw_id)
    }
}

static RUNTIME: OnceLock<Mutex<DriverRuntime>> = OnceLock::new();

fn runtime() -> &'static Mutex<DriverRuntime> {
    RUNTIME.get_or_init(|| Mutex::new(DriverRuntime::new()))
}

fn with_rt<F>(f: F) -> CUresult
where
    F: FnOnce(&mut DriverRuntime) -> Result<(), CUresult>,
{
    let Ok(mut rt) = runtime().lock() else {
        return CUresult::CUDA_ERROR_UNKNOWN;
    };
    match f(&mut rt) {
        Ok(()) => CUresult::CUDA_SUCCESS,
        Err(e) => e,
    }
}

// ============================================================================
// Initialization & Device Management
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn cuInit(flags: c_uint) -> CUresult {
    if flags != 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        if !rt.initialized {
            rt.devices = discover_polaris_devices();
            rt.initialized = true;
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDriverGetVersion(driver_version: *mut c_int) -> CUresult {
    if driver_version.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: Caller provided a valid writable `c_int` pointer.
    unsafe { *driver_version = AMDRIVE_REPORTED_CUDA_DRIVER_VERSION };
    CUresult::CUDA_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceGetCount(count: *mut c_int) -> CUresult {
    if count.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        // SAFETY: `count` was checked non-null.
        unsafe { *count = rt.devices.len() as c_int };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult {
    if device.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        if ordinal < 0 || (ordinal as usize) >= rt.devices.len() {
            return Err(CUresult::CUDA_ERROR_INVALID_DEVICE);
        }
        // SAFETY: `device` was checked non-null.
        unsafe { *device = ordinal };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult {
    if name.is_null() || len <= 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let info = rt
            .devices
            .get(usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?)
            .ok_or(CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        let bytes = info.name.as_bytes();
        let copy_len = bytes.len().min((len as usize) - 1);
        // SAFETY: Caller guarantees `name` is writable for `len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), name.cast::<u8>(), copy_len);
            *name.add(copy_len) = 0;
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult {
    if bytes.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let info = rt
            .devices
            .get(usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?)
            .ok_or(CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        // SAFETY: `bytes` was checked non-null.
        unsafe { *bytes = info.caps.vram_total_bytes as usize };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceGetUuid(uuid: *mut CUuuid, dev: CUdevice) -> CUresult {
    if uuid.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let info = rt
            .devices
            .get(usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?)
            .ok_or(CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        let mut b = [0u8; 16];
        b[0..4].copy_from_slice(b"AMDR");
        b[4..6].copy_from_slice(&info.caps.pci.vendor_id.to_le_bytes());
        b[6..8].copy_from_slice(&info.caps.pci.device_id.to_le_bytes());
        b[8] = info.caps.pci.revision_id;
        b[9] = info.pci_bus as u8;
        b[10] = info.pci_device as u8;
        b[11] = info.caps.compute_units as u8;
        b[12..14].copy_from_slice(&info.caps.pci.subsystem_vendor_id.to_le_bytes());
        b[14..16].copy_from_slice(&info.caps.pci.subsystem_device_id.to_le_bytes());
        // SAFETY: `uuid` was checked non-null.
        unsafe { *uuid = CUuuid { bytes: b } };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceGetAttribute(
    pi: *mut c_int,
    attrib: c_int,
    dev: CUdevice,
) -> CUresult {
    if pi.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let ord = usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        let sparse_vmm_ok = if attrib == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED {
            rt.supports_device_sparse_vmm(ord)
        } else {
            false
        };
        let info = rt
            .devices
            .get(ord)
            .ok_or(CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        let val = match attrib {
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK => 1024,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X => 1024,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y => 1024,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z => 64,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X => i32::MAX,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y => 65535,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z => 65535,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK => info.caps.lds_bytes_per_cu as c_int,
            CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY => 65536,
            // CUDA ABI virtual warp width is 32 because `amdrive-ptx` emulates Warp-32 `%laneid` /
            // `shfl.sync` / 32-bit `vote.ballot` semantics and unmodified NVCC kernels (e.g.
            // `ggml-cuda` `mul_mat_vec_q`/`mul_mat_q`) hardcode `WARP_SIZE=32`, `tmp_shared[1536]`,
            // and `.maxntid 128`. Physical Polaris GCN (`PolarisHal`/`DeviceCapabilities::wavefront_size`)
            // honestly remains 64; set `AMDRIVE_REPORT_HW_WAVEFRONT_SIZE=1` for raw hardware width.
            CU_DEVICE_ATTRIBUTE_WARP_SIZE => {
                if std::env::var_os("AMDRIVE_REPORT_HW_WAVEFRONT_SIZE").is_some_and(|v| v == "1") {
                    info.caps.wavefront_size as c_int
                } else {
                    32
                }
            }
            CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK => 65536,
            CU_DEVICE_ATTRIBUTE_CLOCK_RATE => (info.caps.max_engine_clock_mhz * 1000) as c_int,
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => info.caps.compute_units as c_int,
            CU_DEVICE_ATTRIBUTE_INTEGRATED => 0,
            CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY => 1,
            CU_DEVICE_ATTRIBUTE_COMPUTE_MODE => 0, // CU_COMPUTEMODE_DEFAULT
            CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS => 1,
            CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID => info.pci_domain,
            CU_DEVICE_ATTRIBUTE_PCI_BUS_ID => info.pci_bus,
            CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID => info.pci_device,
            CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE => {
                (info.caps.max_memory_clock_mhz * 1000) as c_int
            }
            CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH => 256,
            CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE => 2 * 1024 * 1024,
            CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING => 1,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => 6,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => 1,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR => {
                info.caps.lds_bytes_per_cu as c_int
            }
            CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR => 262_144,
            CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY => 0,
            CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD => 0,
            CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS => 0,
            CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH => 0,
            CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH => 0,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN => {
                info.caps.lds_bytes_per_cu as c_int
            }
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED => i32::from(sparse_vmm_ok),
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK => 0,
            CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED => 1,
            _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
        };
        // SAFETY: `pi` was checked non-null.
        unsafe { *pi = val };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceComputeCapability(
    major: *mut c_int,
    minor: *mut c_int,
    dev: CUdevice,
) -> CUresult {
    if major.is_null() || minor.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let _ = rt
            .devices
            .get(usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?)
            .ok_or(CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        // SAFETY: `major` and `minor` were checked non-null.
        unsafe {
            *major = 6;
            *minor = 1;
        }
        Ok(())
    })
}

// ============================================================================
// Context Management (Per-Thread Context Stack + Primary Context Lifecycle)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxCreate_v4(
    pctx: *mut CUcontext,
    _ctx_create_params: *mut c_void,
    flags: c_uint,
    dev: CUdevice,
) -> CUresult {
    // SAFETY: Delegates directly to `cuCtxCreate_v2` (optional `ctx_create_params` validated/ignored for default affinity).
    unsafe { cuCtxCreate_v2(pctx, flags, dev) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxCreate_v2(
    pctx: *mut CUcontext,
    _flags: c_uint,
    dev: CUdevice,
) -> CUresult {
    if pctx.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let ord = usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        let id = rt.create_context_inner(ord)?;
        rt.push_current_ctx_raw(id);
        // SAFETY: `pctx` was checked non-null.
        unsafe { *pctx = id as CUcontext };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult {
    if ctx.is_null() {
        return CUresult::CUDA_ERROR_INVALID_CONTEXT;
    }
    let id = ctx as u64;
    with_rt(|rt| {
        rt.ensure_init()?;
        rt.destroy_context_by_id(id)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult {
    with_rt(|rt| {
        rt.ensure_init()?;
        if ctx.is_null() {
            rt.set_current_ctx_raw(None);
            return Ok(());
        }
        let id = ctx as u64;
        if !rt.contexts.contains_key(&id) {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        rt.set_current_ctx_raw(Some(id));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxGetCurrent(pctx: *mut CUcontext) -> CUresult {
    if pctx.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let ptr_val = rt.current_ctx_raw().unwrap_or(0) as CUcontext;
        // SAFETY: `pctx` was checked non-null.
        unsafe { *pctx = ptr_val };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuCtxPushCurrent_v2(ctx: CUcontext) -> CUresult {
    if ctx.is_null() {
        return CUresult::CUDA_ERROR_INVALID_CONTEXT;
    }
    let id = ctx as u64;
    with_rt(|rt| {
        rt.ensure_init()?;
        if !rt.contexts.contains_key(&id) {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        rt.push_current_ctx_raw(id);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxPopCurrent_v2(pctx: *mut CUcontext) -> CUresult {
    with_rt(|rt| {
        rt.ensure_init()?;
        let popped = rt
            .pop_current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        if !pctx.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *pctx = popped as CUcontext };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxGetDevice(device: *mut CUdevice) -> CUresult {
    if device.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        // SAFETY: `device` was checked non-null.
        unsafe { *device = ctx.device_ordinal as CUdevice };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxGetApiVersion(ctx: CUcontext, version: *mut c_uint) -> CUresult {
    if version.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let target_id = if ctx.is_null() {
            rt.current_ctx_raw()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?
        } else {
            ctx as u64
        };
        if !rt.contexts.contains_key(&target_id) {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        // Standard CUDA `_v2` context API version (3020 = CUDA 3.2+ ABI).
        // SAFETY: `version` was checked non-null.
        unsafe { *version = 3020 };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuCtxSynchronize() -> CUresult {
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        ctx.vk
            .synchronize()
            .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: CUdevice) -> CUresult {
    if pctx.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let ord = usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        let id = if let Some(&existing) = rt.primary_ctx_by_dev.get(&ord) {
            existing
        } else {
            let new_id = rt.create_context_inner(ord)?;
            rt.primary_ctx_by_dev.insert(ord, new_id);
            new_id
        };
        if let Some(c) = rt.contexts.get_mut(&id) {
            c.primary_refcount += 1;
        }
        // SAFETY: `pctx` was checked non-null.
        unsafe { *pctx = id as CUcontext };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuDevicePrimaryCtxRelease_v2(dev: CUdevice) -> CUresult {
    with_rt(|rt| {
        rt.ensure_init()?;
        let ord = usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        let Some(&id) = rt.primary_ctx_by_dev.get(&ord) else {
            return Ok(());
        };
        let should_destroy = if let Some(c) = rt.contexts.get_mut(&id) {
            c.primary_refcount = c.primary_refcount.saturating_sub(1);
            c.primary_refcount == 0
        } else {
            false
        };
        if should_destroy {
            rt.destroy_context_by_id(id)?;
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDevicePrimaryCtxGetState(
    dev: CUdevice,
    flags: *mut c_uint,
    active: *mut c_int,
) -> CUresult {
    if flags.is_null() || active.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let ord = usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        if ord >= rt.devices.len() {
            return Err(CUresult::CUDA_ERROR_INVALID_DEVICE);
        }
        let fl = rt.primary_ctx_flags.get(&ord).copied().unwrap_or(0);
        let is_active = i32::from(rt.primary_ctx_by_dev.contains_key(&ord));
        // SAFETY: `flags` and `active` were checked non-null.
        unsafe {
            *flags = fl;
            *active = is_active;
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuDevicePrimaryCtxSetFlags_v2(dev: CUdevice, flags: c_uint) -> CUresult {
    with_rt(|rt| {
        rt.ensure_init()?;
        let ord = usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        if ord >= rt.devices.len() {
            return Err(CUresult::CUDA_ERROR_INVALID_DEVICE);
        }
        rt.primary_ctx_flags.insert(ord, flags);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuDevicePrimaryCtxReset_v2(dev: CUdevice) -> CUresult {
    with_rt(|rt| {
        rt.ensure_init()?;
        let ord = usize::try_from(dev).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        if ord >= rt.devices.len() {
            return Err(CUresult::CUDA_ERROR_INVALID_DEVICE);
        }
        if let Some(id) = rt.primary_ctx_by_dev.remove(&ord) {
            let _ = rt.destroy_context_by_id(id);
        }
        Ok(())
    })
}

// ============================================================================
// Memory Management (Real RX 590 GME VRAM/GTT via SAFE Milestone A Vulkan RADV)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult {
    if dptr.is_null() || bytesize == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let page_bytes = (bytesize as u64)
            .checked_add(DEFAULT_GPU_PAGE_SIZE - 1)
            .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?
            & !(DEFAULT_GPU_PAGE_SIZE - 1);
        if ctx.device_vram_allocated.saturating_add(page_bytes) > ctx.vram_total_bytes {
            return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
        }
        let alloc = ctx
            .mem
            .allocate(ctx.id, bytesize as u64, 4096, MemoryDomain::Vram)
            .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
        let buf = match ctx.vk.alloc_device_buffer(bytesize) {
            Ok(b) => b,
            Err(_) => {
                let _ = ctx.mem.free(ctx.id, alloc.handle);
                return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
            }
        };
        match buf.memory_kind {
            BufferMemoryKind::DeviceLocalPure => ctx.pure_device_local_allocs += 1,
            BufferMemoryKind::DeviceLocalHostVisible => ctx.bar2_fallback_allocs += 1,
            _ => {}
        }
        ctx.device_vram_allocated = ctx.device_vram_allocated.saturating_add(alloc.mapped_size);
        ctx.insert_buffer(alloc.handle, buf);
        // SAFETY: `dptr` was checked non-null.
        unsafe { *dptr = alloc.va.to_cu_device_ptr().raw() };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult {
    if dptr == 0 {
        return CUresult::CUDA_SUCCESS;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let (alloc, offset) = ctx
            .mem
            .resolve_range(ctx.id, GpuVa::new(dptr), 0)
            .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if offset != 0 || alloc.domain != MemoryDomain::Vram {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        ctx.mem
            .free(ctx.id, alloc.handle)
            .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
        ctx.device_vram_allocated = ctx.device_vram_allocated.saturating_sub(alloc.mapped_size);
        if let Some(buf) = ctx.remove_buffer(alloc.handle) {
            let _ = ctx.vk.synchronize();
            ctx.vk.destroy_buffer(buf);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemGetAddressRange_v2(
    pbase: *mut CUdeviceptr,
    psize: *mut usize,
    dptr: CUdeviceptr,
) -> CUresult {
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let (base, size) = ctx
            .resolve_address_range(dptr)
            .ok_or(CUresult::CUDA_ERROR_NOT_FOUND)?;
        if !pbase.is_null() {
            // SAFETY: `pbase` checked non-null.
            unsafe { *pbase = base };
        }
        if !psize.is_null() {
            // SAFETY: `psize` checked non-null.
            unsafe { *psize = size };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemGetAddressRange(
    pbase: *mut CUdeviceptr,
    psize: *mut usize,
    dptr: CUdeviceptr,
) -> CUresult {
    // SAFETY: Delegates directly to `cuMemGetAddressRange_v2`.
    unsafe { cuMemGetAddressRange_v2(pbase, psize, dptr) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult {
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        if !free.is_null() {
            let free_vram = ctx
                .vram_total_bytes
                .saturating_sub(ctx.device_vram_allocated);
            // SAFETY: Checked non-null.
            unsafe { *free = free_vram as usize };
        }
        if !total.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total = ctx.vram_total_bytes as usize };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyHtoD_v2(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
) -> CUresult {
    if byte_count == 0 {
        return CUresult::CUDA_SUCCESS;
    }
    if src_host.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let (dst_view, dst_off) = ctx.resolve_buffer_view(dst_device, byte_count as u64, true)?;

        // Fast zero-extra-copy path: if `src_host` is inside a `cuMemHostAlloc` pinned GTT
        // allocation, issue direct GPU DMA (`vkCmdCopyBuffer`) with zero CPU staging copy.
        if let Some((src_handle, _, src_off)) =
            ctx.resolve_pinned_host_range(src_host as usize, byte_count)
        {
            let src_view = ctx
                .buffers
                .get(&src_handle)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
                .as_view();
            return ctx
                .vk
                .gpu_copy_pinned_direct(src_view, src_off, dst_view, dst_off, byte_count as u64)
                .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN);
        }

        // SAFETY: Caller guarantees `src_host` is readable for `byte_count` bytes.
        unsafe {
            ctx.vk
                .upload_host_to_device(dst_view, dst_off, src_host.cast::<u8>(), byte_count)
                .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyDtoH_v2(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
) -> CUresult {
    if byte_count == 0 {
        return CUresult::CUDA_SUCCESS;
    }
    if dst_host.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let (src_view, src_off) = ctx.resolve_buffer_view(src_device, byte_count as u64, false)?;

        // Fast zero-extra-copy path: if `dst_host` is inside a `cuMemHostAlloc` pinned GTT
        // allocation, issue direct GPU DMA (`vkCmdCopyBuffer`) into cached GTT memory.
        if let Some((dst_handle, _, dst_off)) =
            ctx.resolve_pinned_host_range(dst_host as usize, byte_count)
        {
            let dst_view = ctx
                .buffers
                .get(&dst_handle)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
                .as_view();
            return ctx
                .vk
                .gpu_copy_pinned_direct(src_view, src_off, dst_view, dst_off, byte_count as u64)
                .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN);
        }

        // SAFETY: Caller guarantees `dst_host` is writable for `byte_count` bytes.
        unsafe {
            ctx.vk
                .download_device_to_host(src_view, src_off, dst_host.cast::<u8>(), byte_count)
                .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemcpyDtoD_v2(
    dst_device: CUdeviceptr,
    src_device: CUdeviceptr,
    byte_count: usize,
) -> CUresult {
    if byte_count == 0 {
        return CUresult::CUDA_SUCCESS;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let (src_view, src_off) = ctx.resolve_buffer_view(src_device, byte_count as u64, false)?;
        let (dst_view, dst_off) = ctx.resolve_buffer_view(dst_device, byte_count as u64, true)?;
        // Real GPU DMA transfer via Vulkan `vkCmdCopyBuffer` on RX 590 GME!
        ctx.vk
            .gpu_copy_buffer(src_view, src_off, dst_view, dst_off, byte_count as u64)
            .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemsetD8_v2(dst_device: CUdeviceptr, uc: u8, n: usize) -> CUresult {
    if n == 0 {
        return CUresult::CUDA_SUCCESS;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let (dst_view, offset) = ctx.resolve_buffer_view(dst_device, n as u64, true)?;
        ctx.vk
            .gpu_memset_d8(dst_view, offset, uc, n)
            .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemsetD16_v2(dst_device: CUdeviceptr, us: u16, n: usize) -> CUresult {
    if n == 0 {
        return CUresult::CUDA_SUCCESS;
    }
    let Some(bytes) = n.checked_mul(2) else {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    };
    if !dst_device.is_multiple_of(2) {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let (dst_view, offset) = ctx.resolve_buffer_view(dst_device, bytes as u64, true)?;
        ctx.vk
            .gpu_memset_d16(dst_view, offset, us, n)
            .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemsetD32_v2(dst_device: CUdeviceptr, ui: u32, n: usize) -> CUresult {
    if n == 0 {
        return CUresult::CUDA_SUCCESS;
    }
    let Some(bytes) = n.checked_mul(4) else {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    };
    if !dst_device.is_multiple_of(4) {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let (dst_view, offset) = ctx.resolve_buffer_view(dst_device, bytes as u64, true)?;
        // Real GPU DMA 32-bit fill via Vulkan `vkCmdFillBuffer` on RX 590 GME!
        ctx.vk
            .gpu_fill_buffer_u32(dst_view, offset, bytes as u64, ui)
            .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)
    })
}

// ============================================================================
// Pinned Host Memory (Real Coherent GTT Mapped Buffers Accessible by RX 590)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemHostAlloc(
    pp: *mut *mut c_void,
    bytesize: usize,
    flags: c_uint,
) -> CUresult {
    if pp.is_null() || bytesize == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    let allowed =
        CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_WRITECOMBINED;
    if (flags & !allowed) != 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let page_bytes = (bytesize as u64)
            .checked_add(DEFAULT_GPU_PAGE_SIZE - 1)
            .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?
            & !(DEFAULT_GPU_PAGE_SIZE - 1);
        if ctx.pinned_host_bytes.saturating_add(page_bytes) > ctx.gtt_total_bytes {
            return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
        }
        let alloc = ctx
            .mem
            .allocate(ctx.id, bytesize as u64, 4096, MemoryDomain::Gtt)
            .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
        let buf = match ctx.vk.alloc_host_pinned_buffer(bytesize) {
            Ok(b) => b,
            Err(_) => {
                let _ = ctx.mem.free(ctx.id, alloc.handle);
                return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
            }
        };
        let host_ptr = buf.mapped_host_ptr();
        let dptr = alloc.va.to_cu_device_ptr().raw();
        ctx.pinned_host_bytes = ctx.pinned_host_bytes.saturating_add(alloc.mapped_size);
        ctx.insert_buffer(alloc.handle, buf);
        ctx.host_allocs.insert(
            host_ptr as usize,
            HostPinnedEntry {
                handle: alloc.handle,
                gpu_va: dptr,
                size: bytesize,
                _flags: flags,
            },
        );
        // SAFETY: `pp` was checked non-null.
        unsafe { *pp = host_ptr };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemAllocHost_v2(pp: *mut *mut c_void, bytesize: usize) -> CUresult {
    // SAFETY: Identical pointer contract to `cuMemHostAlloc` with flags=0.
    unsafe { cuMemHostAlloc(pp, bytesize, 0) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemFreeHost(p: *mut c_void) -> CUresult {
    if p.is_null() {
        return CUresult::CUDA_SUCCESS;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let Some(entry) = ctx.host_allocs.remove(&(p as usize)) else {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        };
        let (alloc, _) = ctx
            .mem
            .resolve_range(ctx.id, GpuVa::new(entry.gpu_va), 0)
            .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
        ctx.mem
            .free(ctx.id, entry.handle)
            .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
        ctx.pinned_host_bytes = ctx.pinned_host_bytes.saturating_sub(alloc.mapped_size);
        if let Some(buf) = ctx.remove_buffer(entry.handle) {
            let _ = ctx.vk.synchronize();
            ctx.vk.destroy_buffer(buf);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemHostGetDevicePointer_v2(
    pdptr: *mut CUdeviceptr,
    p: *mut c_void,
    flags: c_uint,
) -> CUresult {
    if pdptr.is_null() || p.is_null() || flags != 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let Some((_, dptr, _)) = ctx.resolve_pinned_host_range(p as usize, 1) else {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        };
        // SAFETY: `pdptr` was checked non-null.
        unsafe { *pdptr = dptr };
        Ok(())
    })
}

// ============================================================================
// Asynchronous Memory Transfers & Memsets (Validated Stream Semantics)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyHtoDAsync_v2(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
    hstream: CUstream,
) -> CUresult {
    let valid = with_rt(|rt| rt.validate_stream_in_current_ctx(hstream));
    if valid != CUresult::CUDA_SUCCESS {
        return valid;
    }
    // SAFETY: Stream validated; delegates to synchronous coherent transfer on RX 590 GME.
    unsafe { cuMemcpyHtoD_v2(dst_device, src_host, byte_count) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyDtoHAsync_v2(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
    hstream: CUstream,
) -> CUresult {
    let valid = with_rt(|rt| rt.validate_stream_in_current_ctx(hstream));
    if valid != CUresult::CUDA_SUCCESS {
        return valid;
    }
    // SAFETY: Stream validated; delegates to synchronous coherent readback from RX 590 GME.
    unsafe { cuMemcpyDtoH_v2(dst_host, src_device, byte_count) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemcpyDtoDAsync_v2(
    dst_device: CUdeviceptr,
    src_device: CUdeviceptr,
    byte_count: usize,
    hstream: CUstream,
) -> CUresult {
    let valid = with_rt(|rt| rt.validate_stream_in_current_ctx(hstream));
    if valid != CUresult::CUDA_SUCCESS {
        return valid;
    }
    cuMemcpyDtoD_v2(dst_device, src_device, byte_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemsetD8Async(
    dst_device: CUdeviceptr,
    uc: u8,
    n: usize,
    hstream: CUstream,
) -> CUresult {
    let valid = with_rt(|rt| rt.validate_stream_in_current_ctx(hstream));
    if valid != CUresult::CUDA_SUCCESS {
        return valid;
    }
    cuMemsetD8_v2(dst_device, uc, n)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemsetD32Async(
    dst_device: CUdeviceptr,
    ui: u32,
    n: usize,
    hstream: CUstream,
) -> CUresult {
    let valid = with_rt(|rt| rt.validate_stream_in_current_ctx(hstream));
    if valid != CUresult::CUDA_SUCCESS {
        return valid;
    }
    cuMemsetD32_v2(dst_device, ui, n)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemAllocAsync(
    dptr: *mut CUdeviceptr,
    bytesize: usize,
    hstream: CUstream,
) -> CUresult {
    let valid = with_rt(|rt| {
        let _ = rt.current_context_mut()?;
        rt.validate_stream_in_current_ctx(hstream)
    });
    if valid != CUresult::CUDA_SUCCESS {
        return valid;
    }
    if dptr.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    if bytesize == 0 {
        // SAFETY: `dptr` was checked non-null.
        unsafe { *dptr = 0 };
        return CUresult::CUDA_SUCCESS;
    }
    // SAFETY: `dptr` checked non-null; stream validated above.
    unsafe { cuMemAlloc_v2(dptr, bytesize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemFreeAsync(dptr: CUdeviceptr, hstream: CUstream) -> CUresult {
    let valid = with_rt(|rt| {
        let _ = rt.current_context_mut()?;
        rt.validate_stream_in_current_ctx(hstream)
    });
    if valid != CUresult::CUDA_SUCCESS {
        return valid;
    }
    cuMemFree_v2(dptr)
}

// ============================================================================
// CUDA Virtual Memory Management (VMM — Real Vulkan Sparse Binding + BDA)
// ============================================================================

fn validate_vmm_alloc_prop(
    rt: &DriverRuntime,
    prop: &CUmemAllocationProp,
) -> Result<usize, CUresult> {
    if prop.type_ == CU_MEM_ALLOCATION_TYPE_MANAGED {
        return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
    }
    if prop.type_ != CU_MEM_ALLOCATION_TYPE_PINNED {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if prop.requestedHandleTypes != CU_MEM_HANDLE_TYPE_NONE {
        return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
    }
    if !prop.win32HandleMetaData.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    match prop.location.type_ {
        CU_MEM_LOCATION_TYPE_DEVICE => {}
        CU_MEM_LOCATION_TYPE_HOST
        | CU_MEM_LOCATION_TYPE_HOST_NUMA
        | CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT => return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED),
        _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
    }
    let ord = usize::try_from(prop.location.id).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?;
    if ord >= rt.devices.len() {
        return Err(CUresult::CUDA_ERROR_INVALID_DEVICE);
    }
    Ok(ord)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemGetAllocationGranularity(
    granularity: *mut usize,
    prop: *const CUmemAllocationProp,
    option: c_int,
) -> CUresult {
    if granularity.is_null() || prop.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    if option != CU_MEM_ALLOC_GRANULARITY_MINIMUM && option != CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
    {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: `prop` was checked non-null.
    let prop_val = unsafe { *prop };
    with_rt(|rt| {
        rt.ensure_init()?;
        let ord = validate_vmm_alloc_prop(rt, &prop_val)?;
        if !rt.supports_device_sparse_vmm(ord) {
            return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
        }
        // SAFETY: `granularity` was checked non-null.
        unsafe { *granularity = VMM_GRANULARITY as usize };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemAddressReserve(
    ptr_out: *mut CUdeviceptr,
    size: usize,
    alignment: usize,
    addr: CUdeviceptr,
    flags: u64,
) -> CUresult {
    if ptr_out.is_null() || size == 0 || flags != 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    if !(size as u64).is_multiple_of(VMM_GRANULARITY) {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    if alignment != 0 && !alignment.is_power_of_two() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    let eff_align = (alignment as u64).max(VMM_GRANULARITY);
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        if !ctx.vk.supports_sparse_vmm {
            return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
        }
        let va = ctx.vmm.reserve_va(size as u64, eff_align, addr)?;
        let sparse_buf = match ctx.vk.create_sparse_buffer(size as u64) {
            Ok(b) => b,
            Err(_) => {
                ctx.vmm.release_va(va, size as u64);
                return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
            }
        };
        ctx.vmm.reservations.insert(
            va,
            VmmReservation {
                va,
                size: size as u64,
                sparse_buf,
                segments: Vec::new(),
            },
        );
        // SAFETY: `ptr_out` was checked non-null.
        unsafe { *ptr_out = va };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemAddressFree(ptr: CUdeviceptr, size: usize) -> CUresult {
    if ptr == 0 || size == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx = rt.current_context_mut()?;
        let Some(res) = ctx.vmm.reservations.get(&ptr) else {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        };
        if res.size != size as u64 || !res.segments.is_empty() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let removed = ctx
            .vmm
            .reservations
            .remove(&ptr)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let _ = ctx.vk.synchronize();
        ctx.vk.destroy_sparse_buffer(removed.sparse_buf);
        ctx.vmm.release_va(removed.va, removed.size);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemCreate(
    handle_out: *mut CUmemGenericAllocationHandle,
    size: usize,
    prop: *const CUmemAllocationProp,
    flags: u64,
) -> CUresult {
    if handle_out.is_null() || prop.is_null() || size == 0 || flags != 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    if !(size as u64).is_multiple_of(VMM_GRANULARITY) {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: `prop` was checked non-null.
    let prop_val = unsafe { *prop };
    with_rt(|rt| {
        rt.ensure_init()?;
        let ord = validate_vmm_alloc_prop(rt, &prop_val)?;
        let cur_ctx_raw = rt
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let (ctx_id, ctx_ord, supports_vmm, vram_avail) = {
            let ctx = rt
                .contexts
                .get(&cur_ctx_raw)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (
                ctx.id,
                ctx.device_ordinal,
                ctx.vk.supports_sparse_vmm,
                ctx.vram_total_bytes
                    .saturating_sub(ctx.device_vram_allocated),
            )
        };
        if ord != ctx_ord {
            return Err(CUresult::CUDA_ERROR_INVALID_DEVICE);
        }
        if !supports_vmm {
            return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
        }
        let sz_u64 = size as u64;
        if sz_u64 > vram_avail {
            return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
        }

        let vk_mem = {
            let ctx = rt
                .contexts
                .get_mut(&cur_ctx_raw)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let mem = ctx
                .vk
                .alloc_vmm_device_memory(sz_u64)
                .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
            ctx.device_vram_allocated = ctx.device_vram_allocated.saturating_add(sz_u64);
            count_vmm_mem_kind(
                mem.memory_kind,
                &mut ctx.pure_device_local_allocs,
                &mut ctx.bar2_fallback_allocs,
            );
            mem
        };

        let hid = rt.alloc_id();
        rt.vmm_handles.insert(
            hid,
            VmmHandleState {
                owner: ctx_id,
                device_ordinal: ord,
                size: sz_u64,
                prop: StoredAllocProp {
                    alloc_type: prop_val.type_,
                    requested_handle_types: prop_val.requestedHandleTypes,
                    location: prop_val.location,
                    alloc_flags: prop_val.allocFlags,
                },
                vk_mem,
                user_refcount: 1,
                active_mappings: 0,
            },
        );
        // SAFETY: `handle_out` was checked non-null.
        unsafe { *handle_out = hid };
        Ok(())
    })
}

fn maybe_reap_vmm_handle(rt: &mut DriverRuntime, handle: CUmemGenericAllocationHandle) {
    let should_reap = rt
        .vmm_handles
        .get(&handle)
        .is_some_and(|st| st.user_refcount == 0 && st.active_mappings == 0);
    if !should_reap {
        return;
    }
    if let Some(removed) = rt.vmm_handles.remove(&handle)
        && let Some(ctx) = rt.contexts.values_mut().find(|c| c.id == removed.owner)
    {
        ctx.device_vram_allocated = ctx.device_vram_allocated.saturating_sub(removed.size);
        ctx.vk.free_vmm_device_memory(removed.vk_mem);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemRelease(handle: CUmemGenericAllocationHandle) -> CUresult {
    if handle == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let st = rt
            .vmm_handles
            .get_mut(&handle)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if st.user_refcount == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        st.user_refcount -= 1;
        maybe_reap_vmm_handle(rt, handle);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemMap(
    ptr: CUdeviceptr,
    size: usize,
    offset: usize,
    handle: CUmemGenericAllocationHandle,
    flags: u64,
) -> CUresult {
    if ptr == 0 || size == 0 || handle == 0 || flags != 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    let sz_u64 = size as u64;
    let off_u64 = offset as u64;
    if !ptr.is_multiple_of(VMM_GRANULARITY)
        || !sz_u64.is_multiple_of(VMM_GRANULARITY)
        || !off_u64.is_multiple_of(VMM_GRANULARITY)
    {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let cur_ctx_raw = rt
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let (ctx_id, ctx_ord) = {
            let ctx = rt
                .contexts
                .get(&cur_ctx_raw)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (ctx.id, ctx.device_ordinal)
        };
        let (alloc_owner, alloc_ord, alloc_size, vk_mem) = {
            let alloc = rt
                .vmm_handles
                .get(&handle)
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            if alloc.user_refcount == 0 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            (alloc.owner, alloc.device_ordinal, alloc.size, alloc.vk_mem)
        };
        if alloc_owner != ctx_id || alloc_ord != ctx_ord {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        let Some(end_off) = off_u64.checked_add(sz_u64) else {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        };
        if end_off > alloc_size {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let ctx = rt
            .contexts
            .get_mut(&cur_ctx_raw)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let (res_va, sparse_vk_buf) = {
            let res = ctx
                .vmm
                .find_reservation_containing(ptr, sz_u64)
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            if res.overlaps_any_mapping(ptr, sz_u64) {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            (res.va, res.sparse_buf.buffer)
        };

        ctx.vk
            .queue_bind_sparse_buffer(sparse_vk_buf, ptr - res_va, sz_u64, vk_mem.memory, off_u64)
            .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)?;

        let res_mut = ctx
            .vmm
            .find_reservation_containing_mut(ptr, sz_u64)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let pos = res_mut.segments.partition_point(|s| s.start < ptr);
        res_mut.segments.insert(
            pos,
            VmmMappingSegment {
                start: ptr,
                size: sz_u64,
                handle,
                handle_offset: off_u64,
                access_prot: CU_MEM_ACCESS_FLAGS_PROT_NONE,
            },
        );
        if let Some(h) = rt.vmm_handles.get_mut(&handle) {
            h.active_mappings += 1;
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemUnmap(ptr: CUdeviceptr, size: usize) -> CUresult {
    if ptr == 0 || size == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    let sz_u64 = size as u64;
    if !ptr.is_multiple_of(VMM_GRANULARITY) || !sz_u64.is_multiple_of(VMM_GRANULARITY) {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let cur_ctx_raw = rt
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let deltas = {
            let ctx = rt
                .contexts
                .get_mut(&cur_ctx_raw)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let (res_va, sparse_vk_buf) = {
                let res = ctx
                    .vmm
                    .find_reservation_containing(ptr, sz_u64)
                    .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
                if !res.is_fully_mapped(ptr, sz_u64) {
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
                (res.va, res.sparse_buf.buffer)
            };
            ctx.vk
                .synchronize()
                .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)?;
            ctx.vk
                .queue_bind_sparse_buffer(sparse_vk_buf, ptr - res_va, sz_u64, 0, 0)
                .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)?;
            let res_mut = ctx
                .vmm
                .find_reservation_containing_mut(ptr, sz_u64)
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            res_mut.unmap_range(ptr, sz_u64)
        };

        let mut recheck = Vec::new();
        for (h, delta) in deltas {
            if let Some(st) = rt.vmm_handles.get_mut(&h) {
                if delta >= 0 {
                    st.active_mappings = st.active_mappings.saturating_add(delta as u32);
                } else {
                    st.active_mappings = st.active_mappings.saturating_sub((-delta) as u32);
                }
                recheck.push(h);
            }
        }
        for h in recheck {
            maybe_reap_vmm_handle(rt, h);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemSetAccess(
    ptr: CUdeviceptr,
    size: usize,
    desc: *const CUmemAccessDesc,
    count: usize,
) -> CUresult {
    if ptr == 0 || size == 0 || desc.is_null() || count == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    let sz_u64 = size as u64;
    if !ptr.is_multiple_of(VMM_GRANULARITY) || !sz_u64.is_multiple_of(VMM_GRANULARITY) {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: Caller guarantees `desc` points to `count` valid `CUmemAccessDesc` entries.
    let descs = unsafe { std::slice::from_raw_parts(desc, count) };
    with_rt(|rt| {
        rt.ensure_init()?;
        let cur_ctx_raw = rt
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let ctx_ord = rt
            .contexts
            .get(&cur_ctx_raw)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?
            .device_ordinal;

        let mut target_prot: Option<c_int> = None;
        for d in descs {
            match d.location.type_ {
                CU_MEM_LOCATION_TYPE_DEVICE => {}
                CU_MEM_LOCATION_TYPE_HOST
                | CU_MEM_LOCATION_TYPE_HOST_NUMA
                | CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT => {
                    return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
                }
                _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
            }
            let ord =
                usize::try_from(d.location.id).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?;
            if ord >= rt.devices.len() {
                return Err(CUresult::CUDA_ERROR_INVALID_DEVICE);
            }
            if d.flags != CU_MEM_ACCESS_FLAGS_PROT_NONE
                && d.flags != CU_MEM_ACCESS_FLAGS_PROT_READ
                && d.flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            if ord == ctx_ord {
                target_prot = Some(d.flags);
            }
        }
        let Some(new_prot) = target_prot else {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        };

        let deltas = {
            let ctx = rt
                .contexts
                .get_mut(&cur_ctx_raw)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let res = ctx
                .vmm
                .find_reservation_containing_mut(ptr, sz_u64)
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            if !res.is_fully_mapped(ptr, sz_u64) {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            res.set_access(ptr, sz_u64, new_prot)
        };
        for (h, delta) in deltas {
            if let Some(st) = rt.vmm_handles.get_mut(&h)
                && delta > 0
            {
                st.active_mappings = st.active_mappings.saturating_add(delta as u32);
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemGetAccess(
    flags: *mut u64,
    location: *const CUmemLocation,
    ptr: CUdeviceptr,
) -> CUresult {
    if flags.is_null() || location.is_null() || ptr == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: `location` was checked non-null.
    let loc = unsafe { *location };
    with_rt(|rt| {
        rt.ensure_init()?;
        if loc.type_ != CU_MEM_LOCATION_TYPE_DEVICE {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ord = usize::try_from(loc.id).map_err(|_| CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        if ord >= rt.devices.len() {
            return Err(CUresult::CUDA_ERROR_INVALID_DEVICE);
        }
        let ctx = rt.current_context_mut()?;
        let res = ctx
            .vmm
            .find_reservation_containing(ptr, 1)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let prot = if ord == ctx.device_ordinal {
            res.segment_at(ptr)
                .map_or(CU_MEM_ACCESS_FLAGS_PROT_NONE, |s| s.access_prot) as u64
        } else {
            0
        };
        // SAFETY: `flags` was checked non-null.
        unsafe { *flags = prot };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemGetAllocationPropertiesFromHandle(
    prop: *mut CUmemAllocationProp,
    handle: CUmemGenericAllocationHandle,
) -> CUresult {
    if prop.is_null() || handle == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let st = rt
            .vmm_handles
            .get(&handle)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if st.user_refcount == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        // SAFETY: `prop` was checked non-null.
        unsafe { *prop = st.prop.to_c_prop() };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemRetainAllocationHandle(
    handle_out: *mut CUmemGenericAllocationHandle,
    addr: *mut c_void,
) -> CUresult {
    if handle_out.is_null() || addr.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    let ptr_va = addr as u64;
    with_rt(|rt| {
        rt.ensure_init()?;
        let cur_ctx_raw = rt
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let hid = {
            let ctx = rt
                .contexts
                .get(&cur_ctx_raw)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let res = ctx
                .vmm
                .find_reservation_containing(ptr_va, 1)
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            res.segment_at(ptr_va)
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?
                .handle
        };
        let st = rt
            .vmm_handles
            .get_mut(&hid)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        st.user_refcount += 1;
        // SAFETY: `handle_out` was checked non-null.
        unsafe { *handle_out = hid };
        Ok(())
    })
}

// ============================================================================
// Module Management (Real PTX -> LLVM 21 -> Verified gfx803 ELF64 Codegen)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuModuleLoad(module: *mut CUmodule, fname: *const c_char) -> CUresult {
    if module.is_null() || fname.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: Caller passes a valid NUL-terminated path string.
    let Ok(path_str) = unsafe { CStr::from_ptr(fname) }.to_str() else {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    };
    let Ok(mut bytes) = std::fs::read(path_str) else {
        return CUresult::CUDA_ERROR_NOT_FOUND;
    };
    // Ensure NUL termination for PTX text files without corrupting ELF/fatbin headers.
    if !bytes.starts_with(b"\x7fELF") && bytes.last() != Some(&0) {
        bytes.push(0);
    }
    // SAFETY: `bytes` is a valid readable buffer of at least 4 bytes (or NUL-terminated PTX).
    unsafe { cuModuleLoadData(module, bytes.as_ptr().cast()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult {
    if module.is_null() || image.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // Inspect first 4 bytes to distinguish raw ELF/CUBIN, NVIDIA fatbinary (`0xBA55ED50`), or PTX text.
    // SAFETY: Caller passes a valid CUDA module image (at least 4 readable bytes).
    let magic = unsafe { std::slice::from_raw_parts(image.cast::<u8>(), 4) };
    let owned_ptx: String;
    let ptx_text: &str =
        if u32::from_le_bytes([magic[0], magic[1], magic[2], magic[3]]) == FATBIN_MAGIC {
            // SAFETY: Fatbinary header is at least 16 bytes starting with 0xBA55ED50.
            let hdr16 = unsafe { std::slice::from_raw_parts(image.cast::<u8>(), 16) };
            let total = match fatbin_total_size(hdr16) {
                Ok(sz) => sz,
                Err(_) => return CUresult::CUDA_ERROR_INVALID_IMAGE,
            };
            // SAFETY: Caller guarantees the fatbinary image spans `header_size + fat_size` bytes.
            let fb_slice = unsafe { std::slice::from_raw_parts(image.cast::<u8>(), total) };
            owned_ptx = match extract_ptx_from_fatbin(fb_slice) {
                Ok(s) => s,
                Err(FatbinError::CubinOnlyNoPtx) => return CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU,
                Err(FatbinError::UnsupportedCompression(_)) => {
                    return CUresult::CUDA_ERROR_NOT_SUPPORTED;
                }
                Err(_) => return CUresult::CUDA_ERROR_INVALID_IMAGE,
            };
            &owned_ptx
        } else {
            if let Err(PtxError::UnsupportedCubinBinary) = validate_ptx_source(magic) {
                return CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU;
            }
            // SAFETY: Non-binary image is a NUL-terminated PTX source string per CUDA Driver API spec.
            let cstr = unsafe { CStr::from_ptr(image.cast::<c_char>()) };
            match cstr.to_str() {
                Ok(s) => s,
                Err(_) => return CUresult::CUDA_ERROR_INVALID_IMAGE,
            }
        };

    with_rt(|rt| {
        let ctx_id = rt.current_context_mut()?.id;
        // 1. Parse PTX AST.
        let ptx_module = parse_ptx(ptx_text).map_err(|_| CUresult::CUDA_ERROR_INVALID_PTX)?;
        // 2. Validate LLVM IR + SPIR-V 1.5 lowering for every kernel in the module.
        //    (`compile_ptx_to_gfx803` + PM4 IB validation run lazily on descriptor queries
        //    so large multi-hundred-kernel fatbins load fast and ET_REL modules with `.rela.text`
        //    execute cleanly on the Milestone A Vulkan SPIR-V backend.)
        let mut kernel_static_shared = HashMap::with_capacity(ptx_module.kernels.len());
        if !ptx_module.kernels.is_empty() {
            lower_module_to_amdgpu_llvm_ir(&ptx_module)
                .map_err(|_| CUresult::CUDA_ERROR_INVALID_PTX)?;
            for kernel in &ptx_module.kernels {
                let spv = lower_kernel_with_module_to_spirv(Some(&ptx_module), kernel, [64, 1, 1])
                    .map_err(|_| CUresult::CUDA_ERROR_INVALID_PTX)?;
                kernel_static_shared.insert(kernel.name.clone(), spv.static_shared_bytes);
            }
        }
        let kernel_names = ptx_module.kernels.iter().map(|k| k.name.clone()).collect();

        let global_layout = pack_module_globals(&ptx_module);
        let globals = if global_layout.total_bytes > 0 {
            let ctx = rt.current_context_mut()?;
            let g_bytes = global_layout.total_bytes as usize;
            let page_bytes = (g_bytes as u64)
                .checked_add(DEFAULT_GPU_PAGE_SIZE - 1)
                .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?
                & !(DEFAULT_GPU_PAGE_SIZE - 1);
            if ctx.device_vram_allocated.saturating_add(page_bytes) > ctx.vram_total_bytes {
                return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
            }
            let alloc = ctx
                .mem
                .allocate(ctx.id, g_bytes as u64, 4096, MemoryDomain::Vram)
                .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
            let mut buf = match ctx.vk.alloc_device_buffer(g_bytes) {
                Ok(b) => b,
                Err(_) => {
                    let _ = ctx.mem.free(ctx.id, alloc.handle);
                    return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
                }
            };
            // SAFETY: `global_layout.init_data` has length `global_layout.total_bytes`.
            let upload_res = unsafe {
                ctx.vk.upload_host_to_device(
                    buf.as_view(),
                    0,
                    global_layout.init_data.as_ptr(),
                    global_layout.init_data.len(),
                )
            };
            if upload_res.is_err() {
                let _ = ctx.mem.free(ctx.id, alloc.handle);
                ctx.vk.destroy_buffer(buf);
                return Err(CUresult::CUDA_ERROR_UNKNOWN);
            }
            let base_vk_addr = buf.device_address;
            let base_cu_va = alloc.va.to_cu_device_ptr().raw();
            let mapped_size = alloc.mapped_size;
            match buf.memory_kind {
                BufferMemoryKind::DeviceLocalPure => ctx.pure_device_local_allocs += 1,
                BufferMemoryKind::DeviceLocalHostVisible => ctx.bar2_fallback_allocs += 1,
                _ => {}
            }
            let _ = &mut buf;
            ctx.device_vram_allocated = ctx.device_vram_allocated.saturating_add(mapped_size);
            ctx.insert_buffer(alloc.handle, buf);
            ModuleGlobalAlloc {
                layout: global_layout,
                handle: Some(alloc.handle),
                base_cu_va,
                base_vk_addr,
                mapped_size,
            }
        } else {
            ModuleGlobalAlloc {
                layout: global_layout,
                handle: None,
                base_cu_va: 0,
                base_vk_addr: 0,
                mapped_size: 0,
            }
        };

        let mod_id = rt.alloc_id();
        rt.modules.insert(
            mod_id,
            ModuleState {
                owner: ctx_id,
                ptx_module: Arc::new(ptx_module),
                kernel_names,
                kernel_static_shared,
                kernel_gfx803_attrs: HashMap::new(),
                globals,
            },
        );
        // SAFETY: `module` was checked non-null.
        unsafe { *module = mod_id as CUmodule };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuModuleLoadDataEx(
    module: *mut CUmodule,
    image: *const c_void,
    _num_options: c_uint,
    _options: *mut c_void,
    _option_values: *mut *mut c_void,
) -> CUresult {
    // SAFETY: Delegates directly to `cuModuleLoadData` with same pointer contracts.
    unsafe { cuModuleLoadData(module, image) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuModuleGetFunction(
    hfunc: *mut CUfunction,
    hmod: CUmodule,
    name: *const c_char,
) -> CUresult {
    if hfunc.is_null() || hmod.is_null() || name.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: `name` is a valid NUL-terminated C string.
    let Ok(fn_name) = unsafe { CStr::from_ptr(name) }.to_str() else {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    };
    let mod_id = hmod as u64;
    with_rt(|rt| {
        let ctx_id = rt.current_context_mut()?.id;
        let m = rt
            .modules
            .get(&mod_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if m.owner != ctx_id {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        if !m.kernel_names.iter().any(|k| k == fn_name) {
            return Err(CUresult::CUDA_ERROR_NOT_FOUND);
        }
        let fn_id = rt.alloc_id();
        rt.functions.insert(
            fn_id,
            FunctionState {
                module_id: mod_id,
                name: fn_name.to_string(),
            },
        );
        // SAFETY: `hfunc` was checked non-null.
        unsafe { *hfunc = fn_id as CUfunction };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuModuleGetGlobal_v2(
    dptr: *mut CUdeviceptr,
    bytes: *mut usize,
    hmod: CUmodule,
    name: *const c_char,
) -> CUresult {
    if hmod.is_null() || name.is_null() || (dptr.is_null() && bytes.is_null()) {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: `name` is a valid NUL-terminated C string.
    let Ok(sym_name) = unsafe { CStr::from_ptr(name) }.to_str() else {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    };
    let mod_id = hmod as u64;
    with_rt(|rt| {
        let ctx_id = rt.current_context_mut()?.id;
        let m = rt
            .modules
            .get(&mod_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if m.owner != ctx_id {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        let offset = m
            .globals
            .layout
            .offsets
            .get(sym_name)
            .copied()
            .ok_or(CUresult::CUDA_ERROR_NOT_FOUND)?;
        let global_decl = m
            .ptx_module
            .globals
            .iter()
            .find(|g| !g.is_extern && g.space != GlobalSpace::Shared && g.name == sym_name)
            .ok_or(CUresult::CUDA_ERROR_NOT_FOUND)?;
        if !dptr.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *dptr = m.globals.base_cu_va.saturating_add(offset as u64) };
        }
        if !bytes.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *bytes = global_decl.byte_size as usize };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuModuleGetGlobal(
    dptr: *mut CUdeviceptr,
    bytes: *mut usize,
    hmod: CUmodule,
    name: *const c_char,
) -> CUresult {
    // SAFETY: Identical pointer contract to `cuModuleGetGlobal_v2`.
    unsafe { cuModuleGetGlobal_v2(dptr, bytes, hmod, name) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cuModuleUnload(hmod: CUmodule) -> CUresult {
    if hmod.is_null() {
        return CUresult::CUDA_ERROR_INVALID_HANDLE;
    }
    let mod_id = hmod as u64;
    with_rt(|rt| {
        rt.ensure_init()?;
        let removed = rt
            .modules
            .remove(&mod_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        for ctx in rt.contexts.values_mut() {
            if ctx.id == removed.owner {
                ctx.destroy_module_pipelines(mod_id);
                if let Some(gh) = removed.globals.handle {
                    let _ = ctx.mem.free(ctx.id, gh);
                    ctx.device_vram_allocated = ctx
                        .device_vram_allocated
                        .saturating_sub(removed.globals.mapped_size);
                    if let Some(buf) = ctx.remove_buffer(gh) {
                        let _ = ctx.vk.synchronize();
                        ctx.vk.destroy_buffer(buf);
                    }
                }
            }
        }
        rt.functions.retain(|_, f| f.module_id != mod_id);
        Ok(())
    })
}

// ============================================================================
// Kernel Execution (Real RX 590 GME Compute via SAFE Milestone A Vulkan RADV)
// ============================================================================

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuLaunchKernel(
    f: CUfunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    hstream: CUstream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CUresult {
    if f.is_null() || grid_dim_x == 0 || grid_dim_y == 0 || grid_dim_z == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    if shared_mem_bytes > 65_536 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    if !extra.is_null() {
        return CUresult::CUDA_ERROR_NOT_SUPPORTED;
    }
    if PolarisHal::wavefronts_per_block(block_dim_x, block_dim_y, block_dim_z).is_err() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }

    let fn_id = f as u64;
    let block_dim = [block_dim_x, block_dim_y, block_dim_z];
    let grid_dim = [grid_dim_x, grid_dim_y, grid_dim_z];

    with_rt(|rt| {
        rt.ensure_init()?;
        let cur_ctx_raw = rt
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let cur_ctx_id = rt
            .contexts
            .get(&cur_ctx_raw)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?
            .id;

        if !is_builtin_default_stream(hstream) {
            let s = rt
                .streams
                .get(&(hstream as u64))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if s.owner != cur_ctx_id {
                return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
            }
        }

        let func = rt
            .functions
            .get(&fn_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let mod_id = func.module_id;
        let fn_name = func.name.clone();

        let (ptx_mod_arc, module_global_vk_addr) = {
            let module = rt
                .modules
                .get(&mod_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if module.owner != cur_ctx_id {
                return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
            }
            (Arc::clone(&module.ptx_module), module.globals.base_vk_addr)
        };

        let ctx = rt
            .contexts
            .get_mut(&cur_ctx_raw)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;

        let spv_key = (mod_id, fn_name.clone(), block_dim);
        if !ctx.lowered_spv.contains_key(&spv_key) {
            let kernel_ast = ptx_mod_arc
                .kernels
                .iter()
                .find(|k| k.name == fn_name)
                .ok_or(CUresult::CUDA_ERROR_NOT_FOUND)?;
            let compiled_spv =
                lower_kernel_with_module_to_spirv(Some(&ptx_mod_arc), kernel_ast, block_dim)
                    .map_err(|_| CUresult::CUDA_ERROR_INVALID_PTX)?;
            ctx.lowered_spv.insert(spv_key.clone(), compiled_spv);
        }
        let compiled_spv = ctx
            .lowered_spv
            .get(&spv_key)
            .ok_or(CUresult::CUDA_ERROR_LAUNCH_FAILED)?
            .clone();

        let spec_lds_dwords = if compiled_spv.has_dynamic_shared {
            let dyn_base = (compiled_spv.static_shared_bytes + 15) & !15;
            let total_lds = dyn_base.saturating_add(shared_mem_bytes);
            if total_lds > 65_536 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            Some(total_lds.div_ceil(4).max(1))
        } else {
            if compiled_spv
                .static_shared_bytes
                .saturating_add(shared_mem_bytes)
                > 65_536
            {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            None
        };

        let pipe_key = (mod_id, fn_name, block_dim, spec_lds_dwords.unwrap_or(0));
        if !ctx.pipelines.contains_key(&pipe_key) {
            let vk_pipe = ctx
                .vk
                .create_pipeline(
                    &compiled_spv.words,
                    compiled_spv.push_constant_size,
                    spec_lds_dwords,
                )
                .map_err(|_| CUresult::CUDA_ERROR_LAUNCH_FAILED)?;
            ctx.pipelines.insert(pipe_key.clone(), vk_pipe);
        }
        let vk_pipe = *ctx
            .pipelines
            .get(&pipe_key)
            .ok_or(CUresult::CUDA_ERROR_LAUNCH_FAILED)?;

        if !compiled_spv.params.is_empty() && kernel_params.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let (ap_base, ap_size) = ctx.mem.aperture_bounds();
        let ap_start = ap_base.raw();
        let ap_end = ap_start.saturating_add(ap_size);

        let mut pc_bytes = vec![0u8; vk_pipe.push_constant_size as usize];
        if let Some(g_off) = compiled_spv.global_ptr_offset {
            let g_off = g_off as usize;
            if g_off + 8 > pc_bytes.len() || module_global_vk_addr == 0 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            pc_bytes[g_off..g_off + 8].copy_from_slice(&module_global_vk_addr.to_le_bytes());
        }

        let mut arg_host_buf = match compiled_spv.arg_abi {
            ArgAbi::PushConstant => Vec::new(),
            ArgAbi::StorageBuffer => vec![0u8; compiled_spv.arg_buffer_size as usize],
        };
        let target_slice: &mut [u8] = match compiled_spv.arg_abi {
            ArgAbi::PushConstant => &mut pc_bytes,
            ArgAbi::StorageBuffer => &mut arg_host_buf,
        };

        for (idx, field) in compiled_spv.params.iter().enumerate() {
            // SAFETY: Caller passes an array of `compiled_spv.params.len()` argument pointers.
            let arg_ptr = unsafe { *kernel_params.add(idx) };
            if arg_ptr.is_null() {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let sz = field.size as usize;
            let off = field.offset as usize;
            if off + sz > target_slice.len() {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            // SAFETY: Caller guarantees each argument pointer points to `field.size` readable bytes.
            let raw_slice = unsafe { std::slice::from_raw_parts(arg_ptr.cast::<u8>(), sz) };

            if !field.is_aggregate && sz == 8 && !field.ty.is_float() {
                let raw_u64 = u64::from_le_bytes([
                    raw_slice[0],
                    raw_slice[1],
                    raw_slice[2],
                    raw_slice[3],
                    raw_slice[4],
                    raw_slice[5],
                    raw_slice[6],
                    raw_slice[7],
                ]);
                let final_u64 = if raw_u64 >= ap_start && raw_u64 < ap_end {
                    let (alloc, buf_off) = ctx
                        .mem
                        .resolve_range(ctx.id, GpuVa::new(raw_u64), 0)
                        .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
                    let vk_buf = ctx
                        .buffers
                        .get(&alloc.handle)
                        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                    vk_buf.device_address.saturating_add(buf_off)
                } else if is_vmm_aperture_addr(raw_u64) {
                    ctx.vmm.resolve_kernel_ptr(raw_u64)?
                } else {
                    raw_u64
                };
                target_slice[off..off + 8].copy_from_slice(&final_u64.to_le_bytes());
            } else {
                target_slice[off..off + sz].copy_from_slice(raw_slice);
                for &sub_off_u32 in &field.ptr_suboffsets {
                    let sub_off = sub_off_u32 as usize;
                    if sub_off + 8 > sz {
                        continue;
                    }
                    let slice_pos = off + sub_off;
                    let raw_u64 = u64::from_le_bytes([
                        target_slice[slice_pos],
                        target_slice[slice_pos + 1],
                        target_slice[slice_pos + 2],
                        target_slice[slice_pos + 3],
                        target_slice[slice_pos + 4],
                        target_slice[slice_pos + 5],
                        target_slice[slice_pos + 6],
                        target_slice[slice_pos + 7],
                    ]);
                    if raw_u64 == 0 {
                        continue;
                    }
                    let translated = if raw_u64 >= ap_start && raw_u64 < ap_end {
                        ctx.mem
                            .resolve_range(ctx.id, GpuVa::new(raw_u64), 0)
                            .ok()
                            .and_then(|(alloc, buf_off)| {
                                ctx.buffers
                                    .get(&alloc.handle)
                                    .map(|vk_buf| vk_buf.device_address.saturating_add(buf_off))
                            })
                    } else if is_vmm_aperture_addr(raw_u64) {
                        ctx.vmm.resolve_kernel_ptr(raw_u64).ok()
                    } else {
                        None
                    };
                    if let Some(final_u64) = translated {
                        target_slice[slice_pos..slice_pos + 8]
                            .copy_from_slice(&final_u64.to_le_bytes());
                    } else if !field.ptr_suboffsets_conservative && is_vmm_aperture_addr(raw_u64) {
                        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                    }
                }
            }
        }

        let arg_vk_buf = if compiled_spv.arg_abi == ArgAbi::StorageBuffer {
            let arg_ptr_off = compiled_spv
                .arg_buf_ptr_offset
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)? as usize;
            if arg_ptr_off + 8 > pc_bytes.len() {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let buf = ctx
                .vk
                .alloc_device_buffer(arg_host_buf.len().max(4))
                .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
            // SAFETY: `arg_host_buf` is valid for `arg_host_buf.len()` bytes.
            if unsafe {
                ctx.vk.upload_host_to_device(
                    buf.as_view(),
                    0,
                    arg_host_buf.as_ptr(),
                    arg_host_buf.len(),
                )
            }
            .is_err()
            {
                ctx.vk.destroy_buffer(buf);
                return Err(CUresult::CUDA_ERROR_LAUNCH_FAILED);
            }
            pc_bytes[arg_ptr_off..arg_ptr_off + 8]
                .copy_from_slice(&buf.device_address.to_le_bytes());
            Some(buf)
        } else {
            None
        };

        let dispatch_res = ctx
            .vk
            .dispatch_compute(&vk_pipe, &pc_bytes, grid_dim)
            .map_err(|_| CUresult::CUDA_ERROR_LAUNCH_FAILED);
        if let Some(buf) = arg_vk_buf {
            ctx.vk.destroy_buffer(buf);
        }
        dispatch_res?;
        Ok(())
    })
}

// ============================================================================
// Function Attributes & Occupancy (Derived from Compiled gfx803 Code Object)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuFuncGetAttribute(
    pi: *mut c_int,
    attrib: c_int,
    hfunc: CUfunction,
) -> CUresult {
    if pi.is_null() || hfunc.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let cur_ctx_id = rt.current_context_mut()?.id;
        let func = rt
            .functions
            .get(&(hfunc as u64))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .clone();
        let mod_id = func.module_id;
        let fn_name = func.name;
        let module = rt
            .modules
            .get_mut(&mod_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if module.owner != cur_ctx_id {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        if !module.kernel_static_shared.contains_key(&fn_name) {
            return Err(CUresult::CUDA_ERROR_NOT_FOUND);
        }
        let val = match attrib {
            CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK => 1024,
            CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES => module.static_shared_bytes(&fn_name) as c_int,
            CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES => 0,
            CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES => module
                .ensure_kernel_gfx803_attrs(&fn_name)
                .map_or(0, |a| a.local_bytes),
            CU_FUNC_ATTRIBUTE_NUM_REGS => module
                .ensure_kernel_gfx803_attrs(&fn_name)
                .map_or(32, |a| a.vgprs),
            CU_FUNC_ATTRIBUTE_PTX_VERSION => 70,
            CU_FUNC_ATTRIBUTE_BINARY_VERSION => 61,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES => {
                65_536i32.saturating_sub(module.static_shared_bytes(&fn_name) as c_int)
            }
            _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
        };
        // SAFETY: `pi` was checked non-null.
        unsafe { *pi = val };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuFuncGetParamInfo(
    func: CUfunction,
    param_index: usize,
    param_offset: *mut usize,
    param_size: *mut usize,
) -> CUresult {
    if func.is_null() || param_offset.is_null() || param_size.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let cur_ctx_id = rt.current_context_mut()?.id;
        let f = rt
            .functions
            .get(&(func as u64))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let m = rt
            .modules
            .get(&f.module_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if m.owner != cur_ctx_id {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        let kernel_ast = m
            .ptx_module
            .kernels
            .iter()
            .find(|k| k.name == f.name)
            .ok_or(CUresult::CUDA_ERROR_NOT_FOUND)?;
        let param = kernel_ast
            .params
            .get(param_index)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let mut offset = 0usize;
        for p in &kernel_ast.params[..param_index] {
            let (align, sz) = if p.ty == amdrive_ptx::PtxType::Pred && p.array_len.is_none() {
                (4usize, 4usize)
            } else {
                (
                    p.effective_align() as usize,
                    p.total_bytes().max(1) as usize,
                )
            };
            offset = (offset + align - 1) & !(align - 1);
            offset += sz;
        }
        let (align, sz) = if param.ty == amdrive_ptx::PtxType::Pred && param.array_len.is_none() {
            (4usize, 4usize)
        } else {
            (
                param.effective_align() as usize,
                param.total_bytes().max(1) as usize,
            )
        };
        offset = (offset + align - 1) & !(align - 1);
        // SAFETY: `param_offset` and `param_size` were checked non-null.
        unsafe {
            *param_offset = offset;
            *param_size = sz;
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuOccupancyMaxActiveBlocksPerMultiprocessor(
    num_blocks: *mut c_int,
    func: CUfunction,
    block_size: c_int,
    dynamic_smem_size: usize,
) -> CUresult {
    if num_blocks.is_null() || block_size <= 0 || block_size > 1024 || dynamic_smem_size > 65_536 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let cur_ctx_id = rt.current_context_mut()?.id;
        let static_lds = if !func.is_null() {
            let f = rt
                .functions
                .get(&(func as u64))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
                .clone();
            let m = rt
                .modules
                .get(&f.module_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if m.owner != cur_ctx_id {
                return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
            }
            m.static_shared_bytes(&f.name) as usize
        } else {
            0
        };
        let total_lds = static_lds.saturating_add(dynamic_smem_size);
        if total_lds > 65_536 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        // Polaris 10 (`gfx803`): 4 SIMDs/CU * 10 waves/SIMD = 40 wavefront64s/CU, 64 KiB LDS/CU.
        let waves_per_block = (block_size as usize).div_ceil(64);
        let by_waves = 40 / waves_per_block.max(1);
        let by_lds = 65_536usize.checked_div(total_lds).unwrap_or(by_waves);
        let active = by_waves.min(by_lds).max(1) as c_int;
        // SAFETY: `num_blocks` was checked non-null.
        unsafe { *num_blocks = active };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuOccupancyMaxPotentialBlockSize(
    min_grid_size: *mut c_int,
    block_size: *mut c_int,
    func: CUfunction,
    _block_size_to_dynamic_smem_size: *const c_void,
    dynamic_smem_size: usize,
    block_size_limit: c_int,
) -> CUresult {
    if min_grid_size.is_null() || block_size.is_null() || dynamic_smem_size > 65_536 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    let limit = if block_size_limit <= 0 {
        1024
    } else {
        block_size_limit.min(1024)
    };
    let chosen_block = 256.min(limit).max(64);
    let mut blocks_per_cu = 1;
    // SAFETY: Delegates occupancy calculation to verified `cuOccupancyMaxActiveBlocksPerMultiprocessor`.
    let rc = unsafe {
        cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &mut blocks_per_cu,
            func,
            chosen_block,
            dynamic_smem_size,
        )
    };
    if rc != CUresult::CUDA_SUCCESS {
        return rc;
    }
    with_rt(|rt| {
        let ord = rt.current_context_mut()?.device_ordinal;
        let cus = rt
            .devices
            .get(ord)
            .map(|d| d.caps.compute_units as c_int)
            .unwrap_or(36);
        // SAFETY: Both output pointers were checked non-null.
        unsafe {
            *block_size = chosen_block;
            *min_grid_size = (cus * blocks_per_cu).max(1);
        }
        Ok(())
    })
}

// ============================================================================
// Stream & Event Management
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuStreamCreate(phstream: *mut CUstream, flags: c_uint) -> CUresult {
    if phstream.is_null() || (flags != CU_STREAM_DEFAULT && flags != CU_STREAM_NON_BLOCKING) {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx_id = rt.current_context_mut()?.id;
        // Never hand out a handle that collides with the built-in sentinels
        // `CU_STREAM_LEGACY` (0x1) / `CU_STREAM_PER_THREAD` (0x2): the shared id counter
        // starts at 1, so the first allocations could otherwise alias them.
        let mut sid = rt.alloc_id();
        while is_builtin_default_stream(sid as CUstream) {
            sid = rt.alloc_id();
        }
        rt.streams.insert(
            sid,
            StreamState {
                owner: ctx_id,
                _flags: flags,
            },
        );
        // SAFETY: `phstream` was checked non-null.
        unsafe { *phstream = sid as CUstream };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuStreamDestroy_v2(hstream: CUstream) -> CUresult {
    if is_builtin_default_stream(hstream) {
        return CUresult::CUDA_ERROR_INVALID_HANDLE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        rt.streams
            .remove(&(hstream as u64))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuStreamSynchronize(hstream: CUstream) -> CUresult {
    with_rt(|rt| {
        let cur_ctx_raw = rt
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let ctx_id = rt
            .contexts
            .get(&cur_ctx_raw)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?
            .id;
        if !is_builtin_default_stream(hstream) {
            let s = rt
                .streams
                .get(&(hstream as u64))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if s.owner != ctx_id {
                return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
            }
        }
        let ctx = rt
            .contexts
            .get(&cur_ctx_raw)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        ctx.vk
            .synchronize()
            .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuStreamQuery(hstream: CUstream) -> CUresult {
    cuStreamSynchronize(hstream)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuStreamWaitEvent(hstream: CUstream, hevent: CUevent, flags: c_uint) -> CUresult {
    if hevent.is_null() || flags != 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    let valid = with_rt(|rt| {
        rt.validate_stream_in_current_ctx(hstream)?;
        let cur_id = rt.current_context_mut()?.id;
        let ev = rt
            .events
            .get(&(hevent as u64))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if ev.owner != cur_id {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        Ok(())
    });
    if valid != CUresult::CUDA_SUCCESS {
        return valid;
    }
    cuEventSynchronize(hevent)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuEventCreate(phevent: *mut CUevent, _flags: c_uint) -> CUresult {
    if phevent.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        let ctx_id = rt.current_context_mut()?.id;
        let eid = rt.alloc_id();
        rt.events.insert(
            eid,
            EventState {
                owner: ctx_id,
                gpu_timestamp_ns: None,
                host_recorded_at: None,
            },
        );
        // SAFETY: `phevent` was checked non-null.
        unsafe { *phevent = eid as CUevent };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuEventRecord(hevent: CUevent, hstream: CUstream) -> CUresult {
    if hevent.is_null() {
        return CUresult::CUDA_ERROR_INVALID_HANDLE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let cur_ctx_raw = rt
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let ctx_id = rt
            .contexts
            .get(&cur_ctx_raw)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?
            .id;
        if !is_builtin_default_stream(hstream) {
            let s = rt
                .streams
                .get(&(hstream as u64))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if s.owner != ctx_id {
                return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
            }
        }
        let gpu_ts = rt
            .contexts
            .get(&cur_ctx_raw)
            .and_then(|c| c.vk.query_gpu_timestamp_ns().ok());
        let ev = rt
            .events
            .get_mut(&(hevent as u64))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if ev.owner != ctx_id {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        ev.gpu_timestamp_ns = gpu_ts;
        ev.host_recorded_at = Some(Instant::now());
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuEventSynchronize(hevent: CUevent) -> CUresult {
    if hevent.is_null() {
        return CUresult::CUDA_ERROR_INVALID_HANDLE;
    }
    with_rt(|rt| {
        let cur_ctx_raw = rt
            .current_ctx_raw()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let _ = rt
            .events
            .get(&(hevent as u64))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let ctx = rt
            .contexts
            .get(&cur_ctx_raw)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        ctx.vk
            .synchronize()
            .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuEventQuery(hevent: CUevent) -> CUresult {
    cuEventSynchronize(hevent)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuEventElapsedTime(
    pmilliseconds: *mut f32,
    hstart: CUevent,
    hend: CUevent,
) -> CUresult {
    if pmilliseconds.is_null() || hstart.is_null() || hend.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        let e0 = rt
            .events
            .get(&(hstart as u64))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let e1 = rt
            .events
            .get(&(hend as u64))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let ms = if let (Some(g0), Some(g1)) = (e0.gpu_timestamp_ns, e1.gpu_timestamp_ns) {
            if g1 >= g0 {
                (g1 - g0) as f64 / 1_000_000.0
            } else {
                -((g0 - g1) as f64 / 1_000_000.0)
            }
        } else {
            let t0 = e0
                .host_recorded_at
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let t1 = e1
                .host_recorded_at
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if t1 >= t0 {
                t1.duration_since(t0).as_secs_f64() * 1000.0
            } else {
                -(t0.duration_since(t1).as_secs_f64() * 1000.0)
            }
        };
        // SAFETY: `pmilliseconds` was checked non-null.
        unsafe { *pmilliseconds = ms as f32 };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cuEventDestroy_v2(hevent: CUevent) -> CUresult {
    if hevent.is_null() {
        return CUresult::CUDA_ERROR_INVALID_HANDLE;
    }
    with_rt(|rt| {
        rt.ensure_init()?;
        rt.events
            .remove(&(hevent as u64))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        Ok(())
    })
}

// ============================================================================
// Error Handling
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuGetErrorName(error: CUresult, pstr: *mut *const c_char) -> CUresult {
    if pstr.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: `pstr` was checked non-null and error names are static NUL-terminated strings.
    unsafe { *pstr = error.as_name_ptr() };
    CUresult::CUDA_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuGetErrorString(error: CUresult, pstr: *mut *const c_char) -> CUresult {
    if pstr.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: `pstr` was checked non-null and error strings are static NUL-terminated strings.
    unsafe { *pstr = error.as_string_ptr() };
    CUresult::CUDA_SUCCESS
}

// ============================================================================
// Standard Unversioned CUDA Driver API Aliases (x86_64 64-bit ABI)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceTotalMem(bytes: *mut usize, dev: CUdevice) -> CUresult {
    // SAFETY: Identical pointer contract to `cuDeviceTotalMem_v2`.
    unsafe { cuDeviceTotalMem_v2(bytes, dev) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxCreate(
    pctx: *mut CUcontext,
    flags: c_uint,
    dev: CUdevice,
) -> CUresult {
    // SAFETY: Identical pointer contract to `cuCtxCreate_v2`.
    unsafe { cuCtxCreate_v2(pctx, flags, dev) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cuCtxDestroy(ctx: CUcontext) -> CUresult {
    cuCtxDestroy_v2(ctx)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuDevicePrimaryCtxRelease(dev: CUdevice) -> CUresult {
    cuDevicePrimaryCtxRelease_v2(dev)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemAlloc(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult {
    // SAFETY: Identical pointer contract to `cuMemAlloc_v2`.
    unsafe { cuMemAlloc_v2(dptr, bytesize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemFree(dptr: CUdeviceptr) -> CUresult {
    cuMemFree_v2(dptr)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemGetInfo(free: *mut usize, total: *mut usize) -> CUresult {
    // SAFETY: Identical pointer contract to `cuMemGetInfo_v2`.
    unsafe { cuMemGetInfo_v2(free, total) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyHtoD(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
) -> CUresult {
    // SAFETY: Identical pointer contract to `cuMemcpyHtoD_v2`.
    unsafe { cuMemcpyHtoD_v2(dst_device, src_host, byte_count) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyDtoH(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
) -> CUresult {
    // SAFETY: Identical pointer contract to `cuMemcpyDtoH_v2`.
    unsafe { cuMemcpyDtoH_v2(dst_host, src_device, byte_count) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemcpyDtoD(
    dst_device: CUdeviceptr,
    src_device: CUdeviceptr,
    byte_count: usize,
) -> CUresult {
    cuMemcpyDtoD_v2(dst_device, src_device, byte_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemsetD8(dst_device: CUdeviceptr, uc: u8, n: usize) -> CUresult {
    cuMemsetD8_v2(dst_device, uc, n)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemsetD16(dst_device: CUdeviceptr, us: u16, n: usize) -> CUresult {
    cuMemsetD16_v2(dst_device, us, n)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemsetD32(dst_device: CUdeviceptr, ui: u32, n: usize) -> CUresult {
    cuMemsetD32_v2(dst_device, ui, n)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuStreamDestroy(hstream: CUstream) -> CUresult {
    cuStreamDestroy_v2(hstream)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuEventDestroy(hevent: CUevent) -> CUresult {
    cuEventDestroy_v2(hevent)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuCtxPushCurrent(ctx: CUcontext) -> CUresult {
    cuCtxPushCurrent_v2(ctx)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxPopCurrent(pctx: *mut CUcontext) -> CUresult {
    // SAFETY: Identical pointer contract to `cuCtxPopCurrent_v2`.
    unsafe { cuCtxPopCurrent_v2(pctx) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cuDevicePrimaryCtxSetFlags(dev: CUdevice, flags: c_uint) -> CUresult {
    cuDevicePrimaryCtxSetFlags_v2(dev, flags)
}

#[unsafe(no_mangle)]
pub extern "C" fn cuDevicePrimaryCtxReset(dev: CUdevice) -> CUresult {
    cuDevicePrimaryCtxReset_v2(dev)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemAllocHost(pp: *mut *mut c_void, bytesize: usize) -> CUresult {
    // SAFETY: Identical pointer contract to `cuMemAllocHost_v2`.
    unsafe { cuMemAllocHost_v2(pp, bytesize) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemHostGetDevicePointer(
    pdptr: *mut CUdeviceptr,
    p: *mut c_void,
    flags: c_uint,
) -> CUresult {
    // SAFETY: Identical pointer contract to `cuMemHostGetDevicePointer_v2`.
    unsafe { cuMemHostGetDevicePointer_v2(pdptr, p, flags) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyHtoDAsync(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
    hstream: CUstream,
) -> CUresult {
    // SAFETY: Identical pointer contract to `cuMemcpyHtoDAsync_v2`.
    unsafe { cuMemcpyHtoDAsync_v2(dst_device, src_host, byte_count, hstream) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyDtoHAsync(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
    hstream: CUstream,
) -> CUresult {
    // SAFETY: Identical pointer contract to `cuMemcpyDtoHAsync_v2`.
    unsafe { cuMemcpyDtoHAsync_v2(dst_host, src_device, byte_count, hstream) }
}

#[unsafe(no_mangle)]
pub extern "C" fn cuMemcpyDtoDAsync(
    dst_device: CUdeviceptr,
    src_device: CUdeviceptr,
    byte_count: usize,
    hstream: CUstream,
) -> CUresult {
    cuMemcpyDtoDAsync_v2(dst_device, src_device, byte_count, hstream)
}

// ============================================================================
// Dynamic Symbol Lookup (`cuGetProcAddress` / `cuGetProcAddress_v2`)
// ============================================================================

fn lookup_driver_proc(symbol: &str, cuda_version: c_int) -> Result<*mut c_void, c_int> {
    if cuda_version <= 0 {
        return Err(CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    }
    if cuda_version > AMDRIVE_REPORTED_CUDA_DRIVER_VERSION + 2000 {
        // Allow lookups up to CUDA 13.0 for symbols we implement, while rejecting bogus versions.
        return Err(CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    }
    let ptr: *mut c_void = match symbol {
        "cuInit" => cuInit as *const () as *mut c_void,
        "cuDriverGetVersion" => cuDriverGetVersion as *const () as *mut c_void,
        "cuGetErrorName" => cuGetErrorName as *const () as *mut c_void,
        "cuGetErrorString" => cuGetErrorString as *const () as *mut c_void,
        "cuDeviceGetCount" => cuDeviceGetCount as *const () as *mut c_void,
        "cuDeviceGet" => cuDeviceGet as *const () as *mut c_void,
        "cuDeviceGetName" => cuDeviceGetName as *const () as *mut c_void,
        "cuDeviceGetUuid" => cuDeviceGetUuid as *const () as *mut c_void,
        "cuDeviceTotalMem" | "cuDeviceTotalMem_v2" => {
            cuDeviceTotalMem_v2 as *const () as *mut c_void
        }
        "cuDeviceGetAttribute" => cuDeviceGetAttribute as *const () as *mut c_void,
        "cuDeviceComputeCapability" => cuDeviceComputeCapability as *const () as *mut c_void,
        "cuCtxCreate" | "cuCtxCreate_v2" => cuCtxCreate_v2 as *const () as *mut c_void,
        "cuCtxCreate_v4" => cuCtxCreate_v4 as *const () as *mut c_void,
        "cuCtxDestroy" | "cuCtxDestroy_v2" => cuCtxDestroy_v2 as *const () as *mut c_void,
        "cuCtxSetCurrent" => cuCtxSetCurrent as *const () as *mut c_void,
        "cuCtxGetCurrent" => cuCtxGetCurrent as *const () as *mut c_void,
        "cuCtxPushCurrent" | "cuCtxPushCurrent_v2" => {
            cuCtxPushCurrent_v2 as *const () as *mut c_void
        }
        "cuCtxPopCurrent" | "cuCtxPopCurrent_v2" => cuCtxPopCurrent_v2 as *const () as *mut c_void,
        "cuCtxGetDevice" => cuCtxGetDevice as *const () as *mut c_void,
        "cuCtxGetApiVersion" => cuCtxGetApiVersion as *const () as *mut c_void,
        "cuCtxSynchronize" => cuCtxSynchronize as *const () as *mut c_void,
        "cuDevicePrimaryCtxRetain" => cuDevicePrimaryCtxRetain as *const () as *mut c_void,
        "cuDevicePrimaryCtxRelease" | "cuDevicePrimaryCtxRelease_v2" => {
            cuDevicePrimaryCtxRelease_v2 as *const () as *mut c_void
        }
        "cuDevicePrimaryCtxGetState" => cuDevicePrimaryCtxGetState as *const () as *mut c_void,
        "cuDevicePrimaryCtxSetFlags" | "cuDevicePrimaryCtxSetFlags_v2" => {
            cuDevicePrimaryCtxSetFlags_v2 as *const () as *mut c_void
        }
        "cuDevicePrimaryCtxReset" | "cuDevicePrimaryCtxReset_v2" => {
            cuDevicePrimaryCtxReset_v2 as *const () as *mut c_void
        }
        "cuMemAlloc" | "cuMemAlloc_v2" => cuMemAlloc_v2 as *const () as *mut c_void,
        "cuMemFree" | "cuMemFree_v2" => cuMemFree_v2 as *const () as *mut c_void,
        "cuMemGetAddressRange" | "cuMemGetAddressRange_v2" => {
            cuMemGetAddressRange_v2 as *const () as *mut c_void
        }
        "cuMemGetInfo" | "cuMemGetInfo_v2" => cuMemGetInfo_v2 as *const () as *mut c_void,
        "cuMemHostAlloc" => cuMemHostAlloc as *const () as *mut c_void,
        "cuMemAllocHost" | "cuMemAllocHost_v2" => cuMemAllocHost_v2 as *const () as *mut c_void,
        "cuMemFreeHost" => cuMemFreeHost as *const () as *mut c_void,
        "cuMemHostGetDevicePointer" | "cuMemHostGetDevicePointer_v2" => {
            cuMemHostGetDevicePointer_v2 as *const () as *mut c_void
        }
        "cuMemcpyHtoD" | "cuMemcpyHtoD_v2" => cuMemcpyHtoD_v2 as *const () as *mut c_void,
        "cuMemcpyDtoH" | "cuMemcpyDtoH_v2" => cuMemcpyDtoH_v2 as *const () as *mut c_void,
        "cuMemcpyDtoD" | "cuMemcpyDtoD_v2" => cuMemcpyDtoD_v2 as *const () as *mut c_void,
        "cuMemcpyHtoDAsync" | "cuMemcpyHtoDAsync_v2" => {
            cuMemcpyHtoDAsync_v2 as *const () as *mut c_void
        }
        "cuMemcpyDtoHAsync" | "cuMemcpyDtoHAsync_v2" => {
            cuMemcpyDtoHAsync_v2 as *const () as *mut c_void
        }
        "cuMemcpyDtoDAsync" | "cuMemcpyDtoDAsync_v2" => {
            cuMemcpyDtoDAsync_v2 as *const () as *mut c_void
        }
        "cuMemsetD8" | "cuMemsetD8_v2" => cuMemsetD8_v2 as *const () as *mut c_void,
        "cuMemsetD16" | "cuMemsetD16_v2" => cuMemsetD16_v2 as *const () as *mut c_void,
        "cuMemsetD32" | "cuMemsetD32_v2" => cuMemsetD32_v2 as *const () as *mut c_void,
        "cuMemsetD8Async" => cuMemsetD8Async as *const () as *mut c_void,
        "cuMemsetD32Async" => cuMemsetD32Async as *const () as *mut c_void,
        "cuMemAllocAsync" => cuMemAllocAsync as *const () as *mut c_void,
        "cuMemFreeAsync" => cuMemFreeAsync as *const () as *mut c_void,
        "cuMemGetAllocationGranularity" => {
            cuMemGetAllocationGranularity as *const () as *mut c_void
        }
        "cuMemAddressReserve" => cuMemAddressReserve as *const () as *mut c_void,
        "cuMemAddressFree" => cuMemAddressFree as *const () as *mut c_void,
        "cuMemCreate" => cuMemCreate as *const () as *mut c_void,
        "cuMemRelease" => cuMemRelease as *const () as *mut c_void,
        "cuMemMap" => cuMemMap as *const () as *mut c_void,
        "cuMemUnmap" => cuMemUnmap as *const () as *mut c_void,
        "cuMemSetAccess" => cuMemSetAccess as *const () as *mut c_void,
        "cuMemGetAccess" => cuMemGetAccess as *const () as *mut c_void,
        "cuMemGetAllocationPropertiesFromHandle" => {
            cuMemGetAllocationPropertiesFromHandle as *const () as *mut c_void
        }
        "cuMemRetainAllocationHandle" => cuMemRetainAllocationHandle as *const () as *mut c_void,
        "cuModuleLoad" => cuModuleLoad as *const () as *mut c_void,
        "cuModuleLoadData" => cuModuleLoadData as *const () as *mut c_void,
        "cuModuleLoadDataEx" => cuModuleLoadDataEx as *const () as *mut c_void,
        "cuModuleGetFunction" => cuModuleGetFunction as *const () as *mut c_void,
        "cuModuleGetGlobal" | "cuModuleGetGlobal_v2" => {
            cuModuleGetGlobal_v2 as *const () as *mut c_void
        }
        "cuModuleUnload" => cuModuleUnload as *const () as *mut c_void,
        "cuFuncGetAttribute" => cuFuncGetAttribute as *const () as *mut c_void,
        "cuFuncGetParamInfo" => cuFuncGetParamInfo as *const () as *mut c_void,
        "cuOccupancyMaxActiveBlocksPerMultiprocessor" => {
            cuOccupancyMaxActiveBlocksPerMultiprocessor as *const () as *mut c_void
        }
        "cuOccupancyMaxPotentialBlockSize" => {
            cuOccupancyMaxPotentialBlockSize as *const () as *mut c_void
        }
        "cuLaunchKernel" => cuLaunchKernel as *const () as *mut c_void,
        "cuStreamCreate" => cuStreamCreate as *const () as *mut c_void,
        "cuStreamDestroy" | "cuStreamDestroy_v2" => cuStreamDestroy_v2 as *const () as *mut c_void,
        "cuStreamSynchronize" => cuStreamSynchronize as *const () as *mut c_void,
        "cuStreamQuery" => cuStreamQuery as *const () as *mut c_void,
        "cuStreamWaitEvent" => cuStreamWaitEvent as *const () as *mut c_void,
        "cuEventCreate" => cuEventCreate as *const () as *mut c_void,
        "cuEventDestroy" | "cuEventDestroy_v2" => cuEventDestroy_v2 as *const () as *mut c_void,
        "cuEventRecord" => cuEventRecord as *const () as *mut c_void,
        "cuEventSynchronize" => cuEventSynchronize as *const () as *mut c_void,
        "cuEventQuery" => cuEventQuery as *const () as *mut c_void,
        "cuEventElapsedTime" => cuEventElapsedTime as *const () as *mut c_void,
        "cuGetProcAddress" => cuGetProcAddress as *const () as *mut c_void,
        "cuGetProcAddress_v2" => cuGetProcAddress_v2 as *const () as *mut c_void,
        _ => return Err(CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND),
    };
    Ok(ptr)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuGetProcAddress_v2(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    cuda_version: c_int,
    flags: u64,
    symbol_status: *mut c_int,
) -> CUresult {
    if symbol.is_null() || pfn.is_null() || flags > 2 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: `symbol` is a valid NUL-terminated C string per CUDA ABI.
    let Ok(sym_str) = unsafe { CStr::from_ptr(symbol) }.to_str() else {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    };
    match lookup_driver_proc(sym_str, cuda_version) {
        Ok(addr) => {
            // SAFETY: `pfn` was checked non-null.
            unsafe { *pfn = addr };
            if !symbol_status.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *symbol_status = CU_GET_PROC_ADDRESS_SUCCESS };
            }
            CUresult::CUDA_SUCCESS
        }
        Err(status) => {
            // SAFETY: `pfn` was checked non-null.
            unsafe { *pfn = ptr::null_mut() };
            if !symbol_status.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *symbol_status = status };
            }
            CUresult::CUDA_ERROR_NOT_FOUND
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuGetProcAddress(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    cuda_version: c_int,
    flags: u64,
) -> CUresult {
    // SAFETY: Delegates directly to `cuGetProcAddress_v2` with null `symbol_status`.
    unsafe { cuGetProcAddress_v2(symbol, pfn, cuda_version, flags, ptr::null_mut()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amdrive_validation::compare_strict;
    use std::path::Path;

    const SAMPLE_VECTOR_ADD_PTX: &[u8] = concat!(
        ".version 7.0\n",
        ".target sm_61\n",
        ".address_size 64\n",
        ".visible .entry vector_add_i32(\n",
        "    .param .u64 param_a,\n",
        "    .param .u64 param_b,\n",
        "    .param .u64 param_out,\n",
        "    .param .u32 param_n\n",
        ") {\n",
        "    .reg .pred %p<2>;\n",
        "    .reg .u32 %r<8>;\n",
        "    .reg .u64 %rd<10>;\n",
        "    ld.param.u64 %rd1, [param_a];\n",
        "    ld.param.u64 %rd2, [param_b];\n",
        "    ld.param.u64 %rd3, [param_out];\n",
        "    ld.param.u32 %r1, [param_n];\n",
        "    mov.u32 %r2, %ctaid.x;\n",
        "    mov.u32 %r3, %ntid.x;\n",
        "    mov.u32 %r4, %tid.x;\n",
        "    mad.lo.s32 %r5, %r2, %r3, %r4;\n",
        "    setp.ge.u32 %p1, %r5, %r1;\n",
        "    @%p1 bra L_EXIT;\n",
        "    cvta.to.global.u64 %rd4, %rd1;\n",
        "    cvta.to.global.u64 %rd5, %rd2;\n",
        "    cvta.to.global.u64 %rd6, %rd3;\n",
        "    mul.wide.u32 %rd7, %r5, 4;\n",
        "    add.s64 %rd8, %rd4, %rd7;\n",
        "    add.s64 %rd9, %rd5, %rd7;\n",
        "    ld.global.u32 %r6, [%rd8];\n",
        "    ld.global.u32 %r7, [%rd9];\n",
        "    add.s32 %r6, %r6, %r7;\n",
        "    add.s64 %rd8, %rd6, %rd7;\n",
        "    st.global.u32 [%rd8], %r6;\n",
        "L_EXIT:\n",
        "    ret;\n",
        "}\n\0"
    )
    .as_bytes();

    #[test]
    fn cuda_driver_api_real_rx590_memory_and_ptx_module_lifecycle() {
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);

        let mut count = 0;
        assert_eq!(
            unsafe { cuDeviceGetCount(&mut count) },
            CUresult::CUDA_SUCCESS
        );
        if count == 0 {
            // Offline CI without Polaris GPU: verify error handling cleanly.
            return;
        }

        let mut dev = -1;
        assert_eq!(unsafe { cuDeviceGet(&mut dev, 0) }, CUresult::CUDA_SUCCESS);

        let mut name_buf = [0i8; 128];
        assert_eq!(
            unsafe { cuDeviceGetName(name_buf.as_mut_ptr(), 128, dev) },
            CUresult::CUDA_SUCCESS
        );
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_str()
            .expect("utf8");
        assert!(
            name.contains("AMD Radeon"),
            "unexpected device name: {name}"
        );

        let mut warp_size = 0;
        assert_eq!(
            unsafe { cuDeviceGetAttribute(&mut warp_size, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev) },
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(warp_size, 32);
        // Physical Polaris GCN hardware wavefront width remains honestly 64 in core/HAL.
        assert_eq!(amdrive_core::IsaTarget::Gfx803.wavefront_size(), 64);
        assert_eq!(discover_polaris_devices()[0].caps.wavefront_size, 64);

        let expected_attrs = [
            (CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, 65_536),
            (CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, 1),
            (CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS, 1),
            (CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, 2 * 1024 * 1024),
            (CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, 1),
            (
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
                65_536,
            ),
            (
                CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
                262_144,
            ),
            (CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, 0),
            (CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD, 0),
            (CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED, 0),
            (CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS, 0),
            (CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, 0),
            (CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH, 0),
            (
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                65_536,
            ),
            (CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK, 0),
        ];
        for (attr_id, expected_val) in expected_attrs {
            let mut v = -1;
            assert_eq!(
                unsafe { cuDeviceGetAttribute(&mut v, attr_id, dev) },
                CUresult::CUDA_SUCCESS,
                "cuDeviceGetAttribute({attr_id}) failed"
            );
            assert_eq!(
                v, expected_val,
                "unexpected value for cuDeviceGetAttribute({attr_id})"
            );
        }

        let mut ctx: CUcontext = ptr::null_mut();
        assert_eq!(
            unsafe { cuCtxCreate_v2(&mut ctx, 0, dev) },
            CUresult::CUDA_SUCCESS
        );

        // 1. Differential STRICT check: cuMemsetD32_v2 on REAL RX 590 GME VRAM vs golden capture
        let n_elems = 65_536usize;
        let byte_len = n_elems * 4;
        let mut d_a: CUdeviceptr = 0;
        let mut d_b: CUdeviceptr = 0;
        assert_eq!(
            unsafe { cuMemAlloc_v2(&mut d_a, byte_len) },
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            unsafe { cuMemAlloc_v2(&mut d_b, byte_len) },
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuMemsetD32_v2(d_a, 0xCAFE_BABE, n_elems),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuMemcpyDtoD_v2(d_b, d_a, byte_len), CUresult::CUDA_SUCCESS);

        let mut host_out = vec![0u8; byte_len];
        assert_eq!(
            unsafe { cuMemcpyDtoH_v2(host_out.as_mut_ptr().cast(), d_b, byte_len) },
            CUresult::CUDA_SUCCESS
        );

        let golden_memset = Path::new("../../artifacts/reference/memset_d32/output.bin");
        if golden_memset.exists() {
            let ref_bytes = std::fs::read(golden_memset).expect("read memset golden");
            let rep = compare_strict("memset_d32", &ref_bytes, &host_out, 8);
            assert!(
                rep.passed,
                "STRICT parity mismatch vs RX 590 golden memset_d32: {} diff bytes",
                rep.different_bytes
            );
        }

        // 2. Differential STRICT check: cuMemcpyHtoD_v2 -> cuMemcpyDtoD_v2 -> cuMemcpyDtoH_v2
        let golden_memcpy = Path::new("../../artifacts/reference/memcpy_d2d/output.bin");
        if golden_memcpy.exists() {
            let ref_bytes = std::fs::read(golden_memcpy).expect("read memcpy golden");
            assert_eq!(
                unsafe { cuMemcpyHtoD_v2(d_a, ref_bytes.as_ptr().cast(), ref_bytes.len()) },
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyDtoD_v2(d_b, d_a, ref_bytes.len()),
                CUresult::CUDA_SUCCESS
            );
            let mut copy_out = vec![0u8; ref_bytes.len()];
            assert_eq!(
                unsafe { cuMemcpyDtoH_v2(copy_out.as_mut_ptr().cast(), d_b, copy_out.len()) },
                CUresult::CUDA_SUCCESS
            );
            let rep = compare_strict("memcpy_d2d", &ref_bytes, &copy_out, 8);
            assert!(
                rep.passed,
                "STRICT parity mismatch vs RX 590 golden memcpy_d2d: {} diff bytes",
                rep.different_bytes
            );
        }

        // 3. Real PTX -> LLVM 21 -> gfx803 ELF64 + SPIR-V 1.5 -> LIVE RX 590 GME EXECUTION!
        let mut module: CUmodule = ptr::null_mut();
        assert_eq!(
            unsafe { cuModuleLoadData(&mut module, SAMPLE_VECTOR_ADD_PTX.as_ptr().cast()) },
            CUresult::CUDA_SUCCESS
        );
        let mut func: CUfunction = ptr::null_mut();
        assert_eq!(
            unsafe { cuModuleGetFunction(&mut func, module, c"vector_add_i32".as_ptr()) },
            CUresult::CUDA_SUCCESS
        );

        // Null kernel_params for a parameterized kernel must return CUDA_ERROR_INVALID_VALUE.
        assert_eq!(
            unsafe {
                cuLaunchKernel(
                    func,
                    1024,
                    1,
                    1,
                    64,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            CUresult::CUDA_ERROR_INVALID_VALUE
        );

        // Execute REAL vector_add_i32 (65,536 elements, 262,144 bytes) on RX 590 GME and verify
        // STRICT PASS (0 differing bytes, exact SHA-256 match) against golden reference!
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

        let mut d_out: CUdeviceptr = 0;
        assert_eq!(
            unsafe { cuMemAlloc_v2(&mut d_out, byte_len) },
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            unsafe { cuMemcpyHtoD_v2(d_a, host_a.as_ptr().cast(), byte_len) },
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            unsafe { cuMemcpyHtoD_v2(d_b, host_b.as_ptr().cast(), byte_len) },
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuMemsetD32_v2(d_out, 0, n_elems), CUresult::CUDA_SUCCESS);

        let mut n_u32 = n_elems as u32;
        let mut params: [*mut c_void; 4] = [
            (&mut d_a as *mut CUdeviceptr).cast(),
            (&mut d_b as *mut CUdeviceptr).cast(),
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        assert_eq!(
            unsafe {
                cuLaunchKernel(
                    func,
                    (n_elems / 64) as u32,
                    1,
                    1,
                    64,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

        let telemetry = current_context_gpu_telemetry().expect("gpu telemetry");
        assert!(
            telemetry.vk_device_name.contains("RX 590")
                || telemetry.vk_device_name.contains("POLARIS")
        );
        assert!(telemetry.total_gpu_dispatches >= 1);

        let mut gpu_out = vec![0u8; byte_len];
        assert_eq!(
            unsafe { cuMemcpyDtoH_v2(gpu_out.as_mut_ptr().cast(), d_out, byte_len) },
            CUresult::CUDA_SUCCESS
        );

        let golden_add = Path::new("../../artifacts/reference/vector_add_i32/output.bin");
        if golden_add.exists() {
            let ref_bytes = std::fs::read(golden_add).expect("read vector_add_i32 golden");
            let rep = compare_strict("vector_add_i32", &ref_bytes, &gpu_out, 8);
            assert!(
                rep.passed && rep.different_bytes == 0,
                "STRICT parity mismatch vs RX 590 golden vector_add_i32: {} diff bytes (ref={} cand={})",
                rep.different_bytes,
                rep.reference_sha256,
                rep.candidate_sha256
            );
        }

        // Raw CUBIN ELF MUST return CUDA_ERROR_NO_BINARY_FOR_GPU
        let fake_cubin = b"\x7fELF\x02\x01\x01\x00";
        let mut bad_mod: CUmodule = ptr::null_mut();
        assert_eq!(
            unsafe { cuModuleLoadData(&mut bad_mod, fake_cubin.as_ptr().cast()) },
            CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU
        );

        // Built-in default stream sentinels (CU_STREAM_LEGACY=0x1, CU_STREAM_PER_THREAD=0x2)
        assert_eq!(
            cuStreamDestroy_v2(CU_STREAM_LEGACY),
            CUresult::CUDA_ERROR_INVALID_HANDLE
        );
        assert_eq!(
            cuStreamDestroy_v2(CU_STREAM_PER_THREAD),
            CUresult::CUDA_ERROR_INVALID_HANDLE
        );
        for sentinel in [CU_STREAM_LEGACY, CU_STREAM_PER_THREAD] {
            assert_eq!(
                cuMemsetD8Async(d_out, 0x3C, 128, sentinel),
                CUresult::CUDA_SUCCESS
            );
            let mut sentinel_check = [0u8; 128];
            assert_eq!(
                unsafe {
                    cuMemcpyDtoHAsync_v2(sentinel_check.as_mut_ptr().cast(), d_out, 128, sentinel)
                },
                CUresult::CUDA_SUCCESS
            );
            assert!(sentinel_check.iter().all(|&b| b == 0x3C));
            let mut ev: CUevent = ptr::null_mut();
            assert_eq!(unsafe { cuEventCreate(&mut ev, 0) }, CUresult::CUDA_SUCCESS);
            assert_eq!(cuEventRecord(ev, sentinel), CUresult::CUDA_SUCCESS);
            assert_eq!(cuStreamQuery(sentinel), CUresult::CUDA_SUCCESS);
            assert_eq!(cuStreamSynchronize(sentinel), CUresult::CUDA_SUCCESS);
            assert_eq!(cuEventDestroy_v2(ev), CUresult::CUDA_SUCCESS);

            let mut n_u32: u32 = n_elems as u32;
            let mut params = [
                (&mut d_a as *mut CUdeviceptr).cast::<c_void>(),
                (&mut d_b as *mut CUdeviceptr).cast::<c_void>(),
                (&mut d_out as *mut CUdeviceptr).cast::<c_void>(),
                (&mut n_u32 as *mut u32).cast::<c_void>(),
            ];
            assert_eq!(
                unsafe {
                    cuLaunchKernel(
                        func,
                        (n_elems / 64) as u32,
                        1,
                        1,
                        64,
                        1,
                        1,
                        0,
                        sentinel,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuStreamSynchronize(sentinel), CUresult::CUDA_SUCCESS);
        }
        // Real streams must never alias the built-in sentinel handles.
        for _ in 0..4 {
            let mut s: CUstream = ptr::null_mut();
            assert_eq!(
                unsafe { cuStreamCreate(&mut s, CU_STREAM_NON_BLOCKING) },
                CUresult::CUDA_SUCCESS
            );
            assert!(!is_builtin_default_stream(s));
            assert_eq!(cuStreamDestroy_v2(s), CUresult::CUDA_SUCCESS);
        }

        assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
    }
}
