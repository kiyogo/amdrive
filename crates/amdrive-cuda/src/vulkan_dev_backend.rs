//! **SAFE MILESTONE A DEVELOPMENT BACKEND (Non-Final)**: Mesa RADV Vulkan 1.2
//! Compute Backend over the official Linux `amdgpu` kernel driver.
//!
//! Strictly adheres to SAFE DEVELOPMENT Rule #24:
//! - Submits ZERO raw PM4 Indirect Buffers onto the primary display GPU.
//! - Executes real compiled `amdrive-ptx` SPIR-V 1.5 (`PhysicalStorageBuffer64`)
//!   compute shaders directly on the physical AMD Radeon RX 590 GME's 36 Polaris CUs.
//! - Allocates real GPU VRAM/GTT buffers with hardware 64-bit `vkGetBufferDeviceAddress`
//!   addresses and runs real GPU `vkCmdCopyBuffer` / `vkCmdFillBuffer` DMA commands.
//! - Measures real GPU hardware timestamps via `VK_QUERY_TYPE_TIMESTAMP` (25 MHz clock).
//! - Explicitly distinguished from Milestone B (native `amdrive.ko` + raw PM4 dispatch,
//!   which remains `BLOCKED` on single-GPU desktop hosts without an isolated secondary GPU).

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;
use std::sync::OnceLock;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

const VK_SUCCESS: i32 = 0;

// VkStructureType values (Khronos Vulkan 1.2 specification)
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_BIND_SPARSE_INFO: u32 = 7;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: u32 = 49;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: u32 = 51;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1_000_060_000;
const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1_000_244_001;

// Vulkan flags & enums
const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);
const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
const VK_QUEUE_COMPUTE_BIT: u32 = 0x2;
const VK_QUEUE_SPARSE_BINDING_BIT: u32 = 0x8;
const VK_BUFFER_CREATE_SPARSE_BINDING_BIT: u32 = 0x1;
const VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT: u32 = 0x2;
const VK_BUFFER_CREATE_SPARSE_ALIASED_BIT: u32 = 0x4;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x1;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x4;
const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: u32 = 0x8;
const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 0x1;
const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: u32 = 0x2;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x1;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x2;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: u32 = 0x0002_0000;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x2;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x1;
const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: u32 = 0x0000_0001;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x0000_0800;
const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x0000_1000;
const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: u32 = 0x0000_2000;
const VK_PIPELINE_STAGE_HOST_BIT: u32 = 0x0000_4000;
const VK_ACCESS_SHADER_READ_BIT: u32 = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x0000_0040;
const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x0000_0800;
const VK_ACCESS_TRANSFER_WRITE_BIT: u32 = 0x0000_1000;
const VK_ACCESS_HOST_READ_BIT: u32 = 0x0000_2000;
const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
const VK_QUERY_RESULT_64_BIT: u32 = 0x1;
const VK_QUERY_RESULT_WAIT_BIT: u32 = 0x2;

// Staging pool configuration: tiered `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` GTT
// buffers with strict LRU eviction under a 64 MiB cap and ping-pong double-buffered streaming
// for large transfers (> 4 MiB).
const STAGING_TIER_SIZES: [usize; 5] = [
    64 * 1024,       // 64 KiB
    256 * 1024,      // 256 KiB
    1024 * 1024,     // 1 MiB
    4 * 1024 * 1024, // 4 MiB
    8 * 1024 * 1024, // 8 MiB
];
const STAGING_SINGLE_SHOT_MAX_BYTES: usize = 4 * 1024 * 1024;
const STAGING_PINGPONG_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const STAGING_POOL_MAX_BYTES: u64 = 64 * 1024 * 1024;

// Verified live on RX 590 GME (`vkGetPhysicalDeviceFeatures2` on Polaris 10 RADV):
const FEAT_IDX_SHADER_FLOAT64: usize = 39;
const FEAT_IDX_SHADER_INT64: usize = 40;
const FEAT_IDX_SHADER_INT16: usize = 41;
const FEAT_IDX_SPARSE_BINDING: usize = 44;
const FEAT_IDX_SPARSE_RESIDENCY_BUFFER: usize = 45;
const FEAT_IDX_SPARSE_RESIDENCY_ALIASED: usize = 52;
const V11_FEAT_IDX_STORAGE_BUFFER_16BIT_ACCESS: usize = 0;
const V12_FEAT_IDX_STORAGE_BUFFER_8BIT_ACCESS: usize = 2;
const V12_FEAT_IDX_SHADER_BUFFER_INT64_ATOMICS: usize = 5;
const V12_FEAT_IDX_SHADER_INT8: usize = 8;
const V12_FEAT_IDX_BUFFER_DEVICE_ADDRESS: usize = 38;
const LIMITS_OFFSET_TIMESTAMP_PERIOD: usize = 424;

// 10-second fence timeout so GPU wait can never silently spin forever
const FENCE_TIMEOUT_NS: u64 = 10_000_000_000;

type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;
type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkShaderModule = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkCommandPool = u64;
type VkFence = u64;
type VkQueryPool = u64;

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C, align(8))]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    _pad_limits: u32,
    limits_raw: [u8; 504],
    sparse_raw: [u8; 20],
    _pad_end: u32,
}

const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceProperties>() == 824);
const _: () = assert!(std::mem::align_of::<VkPhysicalDeviceProperties>() == 8);
const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceProperties, limits_raw) == 296);
const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceProperties, sparse_raw) == 800);
const _: () = assert!(
    std::mem::offset_of!(VkPhysicalDeviceProperties, limits_raw) + LIMITS_OFFSET_TIMESTAMP_PERIOD
        == 720
);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkQueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
struct VkPhysicalDeviceFeatures {
    f: [u32; 55],
}

#[repr(C)]
struct VkPhysicalDeviceVulkan11Features {
    s_type: u32,
    p_next: *mut c_void,
    f: [u32; 12],
}

#[repr(C)]
struct VkPhysicalDeviceVulkan12Features {
    s_type: u32,
    p_next: *mut c_void,
    f: [u32; 47],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const VkPhysicalDeviceFeatures,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    property_flags: u32,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryHeap {
    size: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default)]
struct VkMemoryRequirements {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateFlagsInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    device_mask: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: u64,
    memory_type_index: u32,
}

#[repr(C)]
struct VkBufferDeviceAddressInfo {
    s_type: u32,
    p_next: *const c_void,
    buffer: VkBuffer,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const u64,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkSpecializationMapEntry {
    constant_id: u32,
    offset: u32,
    size: usize,
}

#[repr(C)]
struct VkSpecializationInfo {
    map_entry_count: u32,
    p_map_entries: *const VkSpecializationMapEntry,
    data_size: usize,
    p_data: *const c_void,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
struct VkBufferCopy {
    src_offset: u64,
    dst_offset: u64,
    size: u64,
}

#[repr(C)]
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: u32,
    dst_access_mask: u32,
}

#[repr(C)]
struct VkQueryPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    query_type: u32,
    query_count: u32,
    pipeline_statistics: u32,
}

#[repr(C)]
struct VkSparseMemoryBind {
    resource_offset: u64,
    size: u64,
    memory: VkDeviceMemory,
    memory_offset: u64,
    flags: u32,
}

#[repr(C)]
struct VkSparseBufferMemoryBindInfo {
    buffer: VkBuffer,
    bind_count: u32,
    p_binds: *const VkSparseMemoryBind,
}

#[repr(C)]
struct VkBindSparseInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    buffer_bind_count: u32,
    p_buffer_binds: *const VkSparseBufferMemoryBindInfo,
    image_opaque_bind_count: u32,
    p_image_opaque_binds: *const c_void,
    image_bind_count: u32,
    p_image_binds: *const c_void,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

struct VkApi {
    create_instance:
        unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> i32,
    destroy_instance: unsafe extern "C" fn(VkInstance, *const c_void),
    enumerate_physical_devices:
        unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> i32,
    get_physical_device_properties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties),
    get_physical_device_features:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures),
    get_physical_device_queue_family_properties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
    get_physical_device_memory_properties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
    create_device: unsafe extern "C" fn(
        VkPhysicalDevice,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut VkDevice,
    ) -> i32,
    destroy_device: unsafe extern "C" fn(VkDevice, *const c_void),
    get_device_queue: unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue),
    device_wait_idle: unsafe extern "C" fn(VkDevice) -> i32,
    create_buffer: unsafe extern "C" fn(
        VkDevice,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut VkBuffer,
    ) -> i32,
    destroy_buffer: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
    get_buffer_memory_requirements:
        unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
    get_buffer_device_address:
        unsafe extern "C" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> u64,
    allocate_memory: unsafe extern "C" fn(
        VkDevice,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkDeviceMemory,
    ) -> i32,
    free_memory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
    bind_buffer_memory: unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, u64) -> i32,
    map_memory:
        unsafe extern "C" fn(VkDevice, VkDeviceMemory, u64, u64, u32, *mut *mut c_void) -> i32,
    unmap_memory: unsafe extern "C" fn(VkDevice, VkDeviceMemory),
    create_shader_module: unsafe extern "C" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkShaderModule,
    ) -> i32,
    destroy_shader_module: unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void),
    create_pipeline_layout: unsafe extern "C" fn(
        VkDevice,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkPipelineLayout,
    ) -> i32,
    destroy_pipeline_layout: unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void),
    create_compute_pipelines: unsafe extern "C" fn(
        VkDevice,
        u64,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut VkPipeline,
    ) -> i32,
    destroy_pipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void),
    create_command_pool: unsafe extern "C" fn(
        VkDevice,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkCommandPool,
    ) -> i32,
    destroy_command_pool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void),
    allocate_command_buffers: unsafe extern "C" fn(
        VkDevice,
        *const VkCommandBufferAllocateInfo,
        *mut VkCommandBuffer,
    ) -> i32,
    free_command_buffers:
        unsafe extern "C" fn(VkDevice, VkCommandPool, u32, *const VkCommandBuffer),
    reset_command_buffer: unsafe extern "C" fn(VkCommandBuffer, u32) -> i32,
    begin_command_buffer:
        unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> i32,
    end_command_buffer: unsafe extern "C" fn(VkCommandBuffer) -> i32,
    cmd_bind_pipeline: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline),
    cmd_push_constants:
        unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, u32, u32, u32, *const c_void),
    cmd_dispatch: unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32),
    cmd_copy_buffer:
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy),
    cmd_fill_buffer: unsafe extern "C" fn(VkCommandBuffer, VkBuffer, u64, u64, u32),
    cmd_pipeline_barrier: unsafe extern "C" fn(
        VkCommandBuffer,
        u32,
        u32,
        u32,
        u32,
        *const VkMemoryBarrier,
        u32,
        *const c_void,
        u32,
        *const c_void,
    ),
    create_fence: unsafe extern "C" fn(
        VkDevice,
        *const VkFenceCreateInfo,
        *const c_void,
        *mut VkFence,
    ) -> i32,
    destroy_fence: unsafe extern "C" fn(VkDevice, VkFence, *const c_void),
    reset_fences: unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> i32,
    wait_for_fences: unsafe extern "C" fn(VkDevice, u32, *const VkFence, u32, u64) -> i32,
    queue_submit: unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> i32,
    queue_bind_sparse: unsafe extern "C" fn(VkQueue, u32, *const VkBindSparseInfo, VkFence) -> i32,
    queue_wait_idle: unsafe extern "C" fn(VkQueue) -> i32,
    create_query_pool: unsafe extern "C" fn(
        VkDevice,
        *const VkQueryPoolCreateInfo,
        *const c_void,
        *mut VkQueryPool,
    ) -> i32,
    destroy_query_pool: unsafe extern "C" fn(VkDevice, VkQueryPool, *const c_void),
    cmd_reset_query_pool: unsafe extern "C" fn(VkCommandBuffer, VkQueryPool, u32, u32),
    cmd_write_timestamp: unsafe extern "C" fn(VkCommandBuffer, u32, VkQueryPool, u32),
    get_query_pool_results:
        unsafe extern "C" fn(VkDevice, VkQueryPool, u32, u32, usize, *mut c_void, u64, u32) -> i32,
}

// SAFETY: Vulkan loader function pointers are immutable process-global addresses.
unsafe impl Send for VkApi {}
unsafe impl Sync for VkApi {}

unsafe fn load_sym<T>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
    // SAFETY: Caller holds valid dlopen handle and NUL-terminated symbol name.
    let sym = unsafe { dlsym(handle, name.as_ptr()) };
    if sym.is_null() {
        return Err(format!(
            "missing Vulkan symbol `{}`",
            name.to_string_lossy()
        ));
    }
    // SAFETY: Symbol signature matches Vulkan 1.2 C ABI.
    Ok(unsafe { std::mem::transmute_copy(&sym) })
}

fn vk_api() -> Result<&'static VkApi, String> {
    static API: OnceLock<Result<VkApi, String>> = OnceLock::new();
    let res = API.get_or_init(|| {
        // SAFETY: Loading standard Vulkan loader `libvulkan.so.1`.
        let handle = unsafe { dlopen(c"libvulkan.so.1".as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return Err("failed to dlopen libvulkan.so.1".to_string());
        }
        unsafe {
            Ok(VkApi {
                create_instance: load_sym(handle, c"vkCreateInstance")?,
                destroy_instance: load_sym(handle, c"vkDestroyInstance")?,
                enumerate_physical_devices: load_sym(handle, c"vkEnumeratePhysicalDevices")?,
                get_physical_device_properties: load_sym(handle, c"vkGetPhysicalDeviceProperties")?,
                get_physical_device_features: load_sym(handle, c"vkGetPhysicalDeviceFeatures")?,
                get_physical_device_queue_family_properties: load_sym(
                    handle,
                    c"vkGetPhysicalDeviceQueueFamilyProperties",
                )?,
                get_physical_device_memory_properties: load_sym(
                    handle,
                    c"vkGetPhysicalDeviceMemoryProperties",
                )?,
                create_device: load_sym(handle, c"vkCreateDevice")?,
                destroy_device: load_sym(handle, c"vkDestroyDevice")?,
                get_device_queue: load_sym(handle, c"vkGetDeviceQueue")?,
                device_wait_idle: load_sym(handle, c"vkDeviceWaitIdle")?,
                create_buffer: load_sym(handle, c"vkCreateBuffer")?,
                destroy_buffer: load_sym(handle, c"vkDestroyBuffer")?,
                get_buffer_memory_requirements: load_sym(handle, c"vkGetBufferMemoryRequirements")?,
                get_buffer_device_address: load_sym(handle, c"vkGetBufferDeviceAddress")?,
                allocate_memory: load_sym(handle, c"vkAllocateMemory")?,
                free_memory: load_sym(handle, c"vkFreeMemory")?,
                bind_buffer_memory: load_sym(handle, c"vkBindBufferMemory")?,
                map_memory: load_sym(handle, c"vkMapMemory")?,
                unmap_memory: load_sym(handle, c"vkUnmapMemory")?,
                create_shader_module: load_sym(handle, c"vkCreateShaderModule")?,
                destroy_shader_module: load_sym(handle, c"vkDestroyShaderModule")?,
                create_pipeline_layout: load_sym(handle, c"vkCreatePipelineLayout")?,
                destroy_pipeline_layout: load_sym(handle, c"vkDestroyPipelineLayout")?,
                create_compute_pipelines: load_sym(handle, c"vkCreateComputePipelines")?,
                destroy_pipeline: load_sym(handle, c"vkDestroyPipeline")?,
                create_command_pool: load_sym(handle, c"vkCreateCommandPool")?,
                destroy_command_pool: load_sym(handle, c"vkDestroyCommandPool")?,
                allocate_command_buffers: load_sym(handle, c"vkAllocateCommandBuffers")?,
                free_command_buffers: load_sym(handle, c"vkFreeCommandBuffers")?,
                reset_command_buffer: load_sym(handle, c"vkResetCommandBuffer")?,
                begin_command_buffer: load_sym(handle, c"vkBeginCommandBuffer")?,
                end_command_buffer: load_sym(handle, c"vkEndCommandBuffer")?,
                cmd_bind_pipeline: load_sym(handle, c"vkCmdBindPipeline")?,
                cmd_push_constants: load_sym(handle, c"vkCmdPushConstants")?,
                cmd_dispatch: load_sym(handle, c"vkCmdDispatch")?,
                cmd_copy_buffer: load_sym(handle, c"vkCmdCopyBuffer")?,
                cmd_fill_buffer: load_sym(handle, c"vkCmdFillBuffer")?,
                cmd_pipeline_barrier: load_sym(handle, c"vkCmdPipelineBarrier")?,
                create_fence: load_sym(handle, c"vkCreateFence")?,
                destroy_fence: load_sym(handle, c"vkDestroyFence")?,
                reset_fences: load_sym(handle, c"vkResetFences")?,
                wait_for_fences: load_sym(handle, c"vkWaitForFences")?,
                queue_submit: load_sym(handle, c"vkQueueSubmit")?,
                queue_bind_sparse: load_sym(handle, c"vkQueueBindSparse")?,
                queue_wait_idle: load_sym(handle, c"vkQueueWaitIdle")?,
                create_query_pool: load_sym(handle, c"vkCreateQueryPool")?,
                destroy_query_pool: load_sym(handle, c"vkDestroyQueryPool")?,
                cmd_reset_query_pool: load_sym(handle, c"vkCmdResetQueryPool")?,
                cmd_write_timestamp: load_sym(handle, c"vkCmdWriteTimestamp")?,
                get_query_pool_results: load_sym(handle, c"vkGetQueryPoolResults")?,
            })
        }
    });
    match res {
        Ok(api) => Ok(api),
        Err(e) => Err(e.clone()),
    }
}

/// Physical Vulkan memory placement selected for a buffer allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferMemoryKind {
    /// Pure `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` without `HOST_VISIBLE_BIT`
    /// (full-speed 7.75 GiB GDDR5 VRAM on RX 590 GME; never CPU-mapped).
    DeviceLocalPure,
    /// Fallback `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (256 MiB BAR2 aperture on
    /// RX 590 GME or unified memory on APUs/llvmpipe). Never CPU-read for device buffers.
    DeviceLocalHostVisible,
    /// `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` GTT system memory
    /// (15.12 GiB cached system RAM on RX 590 GME; fast CPU R/W + GPU PCIe DMA).
    HostCachedGtt,
    /// Fallback `HOST_VISIBLE | HOST_COHERENT` GTT if `HOST_CACHED` is unavailable.
    HostCoherentGtt,
}

/// Snapshot of a single `VkMemoryHeap` exposed by the Vulkan physical device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanHeapInfo {
    pub index: u32,
    pub size_bytes: u64,
    pub is_device_local: bool,
}

/// Snapshot of a single `VkMemoryType` exposed by the Vulkan physical device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanMemoryTypeInfo {
    pub index: u32,
    pub heap_index: u32,
    pub property_flags: u32,
}

/// Live statistics for the per-context cached GTT staging buffer pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StagingPoolStats {
    pub current_bytes: u64,
    pub peak_bytes: u64,
    pub free_buffer_count: usize,
    pub allocations: u64,
    pub reuses: u64,
    pub evictions: u64,
}

/// Real RX 590 GME GPU buffer managed by Vulkan RADV.
///
/// Device allocations (`cuMemAlloc_v2`) reside in pure `DEVICE_LOCAL` GDDR5 VRAM with
/// `mapped_ptr == null` and hardware 64-bit `bufferDeviceAddress`. Pinned host allocations
/// (`cuMemHostAlloc`) and staging buffers reside in `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
/// GTT with a persistent CPU mapping.
#[derive(Debug)]
pub(crate) struct VulkanBuffer {
    pub(crate) buffer: VkBuffer,
    pub(crate) memory: VkDeviceMemory,
    pub(crate) device_address: u64,
    mapped_ptr: *mut u8,
    requested_len: usize,
    pub(crate) allocated_size: u64,
    pub(crate) memory_type_index: u32,
    pub(crate) memory_kind: BufferMemoryKind,
}

// SAFETY: `VulkanBuffer` is accessed exclusively while holding the global runtime Mutex.
unsafe impl Send for VulkanBuffer {}

impl VulkanBuffer {
    pub(crate) fn mapped_host_ptr(&self) -> *mut c_void {
        self.mapped_ptr.cast::<c_void>()
    }

    pub(crate) fn is_host_cached(&self) -> bool {
        self.memory_kind == BufferMemoryKind::HostCachedGtt && !self.mapped_ptr.is_null()
    }

    pub(crate) fn as_view(&self) -> VkBufferView {
        VkBufferView {
            buffer: self.buffer,
            max_len: self.requested_len as u64,
            mapped_ptr: self.mapped_ptr,
            is_host_cached: self.is_host_cached(),
        }
    }
}

/// Non-owning handle view shared uniformly across contiguous `VulkanBuffer`s and
/// sparse VMM `VulkanSparseBuffer`s for DMA, fill, and memset operations.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VkBufferView {
    pub(crate) buffer: VkBuffer,
    pub(crate) max_len: u64,
    pub(crate) mapped_ptr: *mut u8,
    pub(crate) is_host_cached: bool,
}

/// Real sparse-resident Vulkan buffer (`VK_BUFFER_CREATE_SPARSE_BINDING_BIT | SPARSE_RESIDENCY_BIT`)
/// with a single contiguous 64-bit hardware GPU VA (`vkGetBufferDeviceAddress`) whose physical
/// pages are bound/unbound dynamically via `vkQueueBindSparse`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VulkanSparseBuffer {
    pub(crate) buffer: VkBuffer,
    pub(crate) size: u64,
    pub(crate) device_address: u64,
}

impl VulkanSparseBuffer {
    pub(crate) fn as_view(&self) -> VkBufferView {
        VkBufferView {
            buffer: self.buffer,
            max_len: self.size,
            mapped_ptr: ptr::null_mut(),
            is_host_cached: false,
        }
    }
}

/// Physical `VkDeviceMemory` chunk backing `CUmemGenericAllocationHandle`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VmmDeviceMemory {
    pub(crate) memory: VkDeviceMemory,
    pub(crate) memory_kind: BufferMemoryKind,
}

#[derive(Debug)]
struct StagingBuffer {
    vk: VulkanBuffer,
    capacity: usize,
    last_used_seq: u64,
}

/// Reusable per-context pool of persistently mapped `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
/// GTT staging buffers with tiered bucket sizing and strict LRU eviction under a byte cap.
#[derive(Debug)]
struct StagingPool {
    free_list: Vec<StagingBuffer>,
    current_bytes: u64,
    peak_bytes: u64,
    allocations: u64,
    reuses: u64,
    evictions: u64,
    next_seq: u64,
    max_bytes: u64,
}

impl StagingPool {
    fn new(max_bytes: u64) -> Self {
        Self {
            free_list: Vec::new(),
            current_bytes: 0,
            peak_bytes: 0,
            allocations: 0,
            reuses: 0,
            evictions: 0,
            next_seq: 1,
            max_bytes,
        }
    }

    fn bucket_size(min_bytes: usize) -> usize {
        for &tier in &STAGING_TIER_SIZES {
            if min_bytes <= tier {
                return tier;
            }
        }
        // Round any oversized single request up to 4 KiB page granularity.
        (min_bytes + 4095) & !4095
    }

    fn stats(&self) -> StagingPoolStats {
        StagingPoolStats {
            current_bytes: self.current_bytes,
            peak_bytes: self.peak_bytes,
            free_buffer_count: self.free_list.len(),
            allocations: self.allocations,
            reuses: self.reuses,
            evictions: self.evictions,
        }
    }

    fn evict_lru_to_fit(&mut self, api: &VkApi, device: VkDevice, incoming_bytes: u64) {
        while self.current_bytes.saturating_add(incoming_bytes) > self.max_bytes
            && !self.free_list.is_empty()
        {
            if let Some((lru_idx, _)) = self
                .free_list
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| b.last_used_seq)
            {
                let evicted = self.free_list.swap_remove(lru_idx);
                self.current_bytes = self.current_bytes.saturating_sub(evicted.vk.allocated_size);
                self.evictions += 1;
                destroy_vk_buffer_raw(api, device, evicted.vk);
            } else {
                break;
            }
        }
    }

    fn acquire(
        &mut self,
        api: &VkApi,
        device: VkDevice,
        mem_props: &VkPhysicalDeviceMemoryProperties,
        min_bytes: usize,
    ) -> Result<StagingBuffer, String> {
        let bucket = Self::bucket_size(min_bytes.max(1));

        // 1. Prefer the most-recently-used buffer of exact bucket size (warm CPU L3/TLB).
        let exact_match = self
            .free_list
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity == bucket)
            .max_by_key(|(_, b)| b.last_used_seq)
            .map(|(idx, _)| idx);

        if let Some(idx) = exact_match {
            self.reuses += 1;
            return Ok(self.free_list.swap_remove(idx));
        }

        // 2. Otherwise reuse the smallest free buffer >= bucket (up to 4x) to avoid churn.
        let near_match = self
            .free_list
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity >= bucket && b.capacity <= bucket.saturating_mul(4))
            .min_by_key(|(_, b)| (b.capacity, std::cmp::Reverse(b.last_used_seq)))
            .map(|(idx, _)| idx);

        if let Some(idx) = near_match {
            self.reuses += 1;
            return Ok(self.free_list.swap_remove(idx));
        }

        // 3. Evict LRU idle staging buffers if adding `bucket` would exceed the pool budget.
        self.evict_lru_to_fit(api, device, bucket as u64);

        let vk = alloc_staging_vk_buffer(api, device, mem_props, bucket)?;
        self.current_bytes = self.current_bytes.saturating_add(vk.allocated_size);
        if self.current_bytes > self.peak_bytes {
            self.peak_bytes = self.current_bytes;
        }
        self.allocations += 1;
        let seq = self.next_seq;
        self.next_seq += 1;
        Ok(StagingBuffer {
            vk,
            capacity: bucket,
            last_used_seq: seq,
        })
    }

    fn release(&mut self, api: &VkApi, device: VkDevice, mut buf: StagingBuffer) {
        buf.last_used_seq = self.next_seq;
        self.next_seq += 1;
        self.free_list.push(buf);
        self.evict_lru_to_fit(api, device, 0);
    }

    fn destroy_all(&mut self, api: &VkApi, device: VkDevice) {
        for entry in self.free_list.drain(..) {
            self.current_bytes = self.current_bytes.saturating_sub(entry.vk.allocated_size);
            destroy_vk_buffer_raw(api, device, entry.vk);
        }
        self.current_bytes = 0;
    }
}

#[derive(Clone, Copy, Debug)]
struct CommandSlot {
    cmd: VkCommandBuffer,
    fence: VkFence,
}

/// Compiled Mesa RADV `gfx803` Vulkan compute pipeline for a specific `(kernel, block_dim)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VulkanComputePipeline {
    shader_module: VkShaderModule,
    layout: VkPipelineLayout,
    pipeline: VkPipeline,
    pub(crate) push_constant_size: u32,
}

/// Explicitly marked SAFE Milestone A Development Compute Backend (Mesa RADV Vulkan 1.2
/// over official Linux `amdgpu`).
pub(crate) struct DevelopmentVulkanComputeBackend {
    api: &'static VkApi,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    cmd_pool: VkCommandPool,
    query_pool: VkQueryPool,
    general_slot: CommandSlot,
    transfer_slots: [CommandSlot; 2],
    staging_pool: StagingPool,
    mem_props: VkPhysicalDeviceMemoryProperties,
    timestamp_period_ns: f32,
    pub(crate) supports_sparse_vmm: bool,
    pub(crate) supports_sparse_aliased: bool,
    pub(crate) sparse_memory_type_bits: u32,
    pub(crate) device_name: String,
    pub(crate) total_gpu_dispatches: u64,
    pub(crate) last_gpu_dispatch_ns: u64,
    pub(crate) direct_pinned_dma_transfers: u64,
    pub(crate) staged_h2d_transfers: u64,
    pub(crate) staged_d2h_transfers: u64,
}

// SAFETY: Owned exclusively by `ContextState` behind the global runtime Mutex.
unsafe impl Send for DevelopmentVulkanComputeBackend {}

impl DevelopmentVulkanComputeBackend {
    pub(crate) fn open(vendor_id: u16, device_id: u16) -> Result<Self, String> {
        let api = vk_api()?;

        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: c"amdrive-milestone-a".as_ptr(),
            application_version: 1,
            p_engine_name: c"amdrive".as_ptr(),
            engine_version: 1,
            api_version: VK_API_VERSION_1_2,
        };
        let inst_ci = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut instance: VkInstance = ptr::null_mut();
        let rc = unsafe { (api.create_instance)(&inst_ci, ptr::null(), &mut instance) };
        if rc != VK_SUCCESS || instance.is_null() {
            return Err(format!("vkCreateInstance failed: {rc}"));
        }

        let mut dev_count = 0u32;
        let rc =
            unsafe { (api.enumerate_physical_devices)(instance, &mut dev_count, ptr::null_mut()) };
        if rc != VK_SUCCESS || dev_count == 0 {
            unsafe { (api.destroy_instance)(instance, ptr::null()) };
            return Err(format!(
                "vkEnumeratePhysicalDevices failed: rc={rc}, count={dev_count}"
            ));
        }
        let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
        let rc = unsafe {
            (api.enumerate_physical_devices)(instance, &mut dev_count, phys_devs.as_mut_ptr())
        };
        if rc != VK_SUCCESS {
            unsafe { (api.destroy_instance)(instance, ptr::null()) };
            return Err(format!("vkEnumeratePhysicalDevices list failed: {rc}"));
        }

        let mut chosen_phys: VkPhysicalDevice = ptr::null_mut();
        let mut device_name = String::new();
        let mut timestamp_period_ns = 40.0f32;
        for &phys in &phys_devs {
            let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
            unsafe { (api.get_physical_device_properties)(phys, &mut props) };
            let exact_match =
                props.vendor_id == u32::from(vendor_id) && props.device_id == u32::from(device_id);
            let amd_discrete = props.vendor_id == 0x1002
                && props.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            if exact_match || (chosen_phys.is_null() && amd_discrete) {
                chosen_phys = phys;
                device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                let tp_bytes: [u8; 4] = props.limits_raw
                    [LIMITS_OFFSET_TIMESTAMP_PERIOD..LIMITS_OFFSET_TIMESTAMP_PERIOD + 4]
                    .try_into()
                    .unwrap_or([0, 0, 0x20, 0x42]);
                let tp = f32::from_le_bytes(tp_bytes);
                if tp > 0.0 && tp.is_finite() {
                    timestamp_period_ns = tp;
                }
                if exact_match {
                    break;
                }
            }
        }
        if chosen_phys.is_null() {
            unsafe { (api.destroy_instance)(instance, ptr::null()) };
            return Err(format!(
                "no discrete AMD Vulkan physical device matching {vendor_id:04x}:{device_id:04x}"
            ));
        }

        let mut qf_count = 0u32;
        unsafe {
            (api.get_physical_device_queue_family_properties)(
                chosen_phys,
                &mut qf_count,
                ptr::null_mut(),
            );
        }
        let mut qf_props = vec![VkQueueFamilyProperties::default(); qf_count as usize];
        unsafe {
            (api.get_physical_device_queue_family_properties)(
                chosen_phys,
                &mut qf_count,
                qf_props.as_mut_ptr(),
            );
        }
        let Some(qfamily) = qf_props
            .iter()
            .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
        else {
            unsafe { (api.destroy_instance)(instance, ptr::null()) };
            return Err("no Vulkan compute queue family on AMD GPU".to_string());
        };

        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        unsafe { (api.get_physical_device_memory_properties)(chosen_phys, &mut mem_props) };

        let mut phys_feats = VkPhysicalDeviceFeatures { f: [0; 55] };
        // SAFETY: `chosen_phys` is a valid Vulkan physical device.
        unsafe { (api.get_physical_device_features)(chosen_phys, &mut phys_feats) };
        let queue_has_sparse = (qf_props[qfamily].queue_flags & VK_QUEUE_SPARSE_BINDING_BIT) != 0;
        let has_sparse_binding = phys_feats.f[FEAT_IDX_SPARSE_BINDING] != 0;
        let has_sparse_residency = phys_feats.f[FEAT_IDX_SPARSE_RESIDENCY_BUFFER] != 0;
        let has_sparse_aliased = phys_feats.f[FEAT_IDX_SPARSE_RESIDENCY_ALIASED] != 0;
        let supports_sparse_vmm = queue_has_sparse && has_sparse_binding && has_sparse_residency;
        let supports_sparse_aliased = supports_sparse_vmm && has_sparse_aliased;

        let mut feats = VkPhysicalDeviceFeatures { f: [0; 55] };
        feats.f[FEAT_IDX_SHADER_INT64] = 1;
        feats.f[FEAT_IDX_SHADER_FLOAT64] = 1;
        feats.f[FEAT_IDX_SHADER_INT16] = 1;
        if supports_sparse_vmm {
            feats.f[FEAT_IDX_SPARSE_BINDING] = 1;
            feats.f[FEAT_IDX_SPARSE_RESIDENCY_BUFFER] = 1;
            if supports_sparse_aliased {
                feats.f[FEAT_IDX_SPARSE_RESIDENCY_ALIASED] = 1;
            }
        }
        let mut v12_feats = VkPhysicalDeviceVulkan12Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            p_next: ptr::null_mut(),
            f: [0; 47],
        };
        v12_feats.f[V12_FEAT_IDX_STORAGE_BUFFER_8BIT_ACCESS] = 1;
        v12_feats.f[V12_FEAT_IDX_SHADER_BUFFER_INT64_ATOMICS] = 1;
        v12_feats.f[V12_FEAT_IDX_SHADER_INT8] = 1;
        v12_feats.f[V12_FEAT_IDX_BUFFER_DEVICE_ADDRESS] = 1;
        let mut v11_feats = VkPhysicalDeviceVulkan11Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            p_next: (&mut v12_feats as *mut VkPhysicalDeviceVulkan12Features).cast(),
            f: [0; 12],
        };
        v11_feats.f[V11_FEAT_IDX_STORAGE_BUFFER_16BIT_ACCESS] = 1;

        let prio = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: qfamily as u32,
            queue_count: 1,
            p_queue_priorities: &prio,
        };
        let dci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: (&v11_feats as *const VkPhysicalDeviceVulkan11Features).cast(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &qci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: &feats,
        };
        let mut device: VkDevice = ptr::null_mut();
        let rc = unsafe { (api.create_device)(chosen_phys, &dci, ptr::null(), &mut device) };
        if rc != VK_SUCCESS || device.is_null() {
            unsafe { (api.destroy_instance)(instance, ptr::null()) };
            return Err(format!("vkCreateDevice(Vulkan 1.2 + BDA) failed: {rc}"));
        }

        let mut queue: VkQueue = ptr::null_mut();
        unsafe { (api.get_device_queue)(device, qfamily as u32, 0, &mut queue) };

        let cp_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: qfamily as u32,
        };
        let mut cmd_pool: VkCommandPool = 0;
        let rc = unsafe { (api.create_command_pool)(device, &cp_ci, ptr::null(), &mut cmd_pool) };
        if rc != VK_SUCCESS {
            unsafe {
                (api.destroy_device)(device, ptr::null());
                (api.destroy_instance)(instance, ptr::null());
            }
            return Err(format!("vkCreateCommandPool failed: {rc}"));
        }

        let qp_ci = VkQueryPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            query_type: VK_QUERY_TYPE_TIMESTAMP,
            query_count: 2,
            pipeline_statistics: 0,
        };
        let mut query_pool: VkQueryPool = 0;
        // SAFETY: `device` is a valid Vulkan 1.2 logical device and `qp_ci` is initialized.
        let rc = unsafe { (api.create_query_pool)(device, &qp_ci, ptr::null(), &mut query_pool) };
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up partially initialized Vulkan objects in reverse creation order.
            unsafe {
                (api.destroy_command_pool)(device, cmd_pool, ptr::null());
                (api.destroy_device)(device, ptr::null());
                (api.destroy_instance)(instance, ptr::null());
            }
            return Err(format!("vkCreateQueryPool failed: {rc}"));
        }

        let general_slot = match create_command_slot(api, device, cmd_pool) {
            Ok(slot) => slot,
            Err(e) => {
                // SAFETY: Cleaning up partially initialized Vulkan objects in reverse creation order.
                unsafe {
                    (api.destroy_query_pool)(device, query_pool, ptr::null());
                    (api.destroy_command_pool)(device, cmd_pool, ptr::null());
                    (api.destroy_device)(device, ptr::null());
                    (api.destroy_instance)(instance, ptr::null());
                }
                return Err(e);
            }
        };
        let transfer_slot_0 = match create_command_slot(api, device, cmd_pool) {
            Ok(slot) => slot,
            Err(e) => {
                destroy_command_slot(api, device, cmd_pool, general_slot);
                // SAFETY: Cleaning up partially initialized Vulkan objects in reverse creation order.
                unsafe {
                    (api.destroy_query_pool)(device, query_pool, ptr::null());
                    (api.destroy_command_pool)(device, cmd_pool, ptr::null());
                    (api.destroy_device)(device, ptr::null());
                    (api.destroy_instance)(instance, ptr::null());
                }
                return Err(e);
            }
        };
        let transfer_slot_1 = match create_command_slot(api, device, cmd_pool) {
            Ok(slot) => slot,
            Err(e) => {
                destroy_command_slot(api, device, cmd_pool, transfer_slot_0);
                destroy_command_slot(api, device, cmd_pool, general_slot);
                // SAFETY: Cleaning up partially initialized Vulkan objects in reverse creation order.
                unsafe {
                    (api.destroy_query_pool)(device, query_pool, ptr::null());
                    (api.destroy_command_pool)(device, cmd_pool, ptr::null());
                    (api.destroy_device)(device, ptr::null());
                    (api.destroy_instance)(instance, ptr::null());
                }
                return Err(e);
            }
        };

        let (sparse_memory_type_bits, sparse_alignment) = if supports_sparse_vmm {
            probe_sparse_buffer_reqs(api, device, supports_sparse_aliased).unwrap_or((0, 4096))
        } else {
            (0, 4096)
        };
        let sparse_vmm_ready = supports_sparse_vmm
            && sparse_memory_type_bits != 0
            && crate::vmm::VMM_GRANULARITY.is_multiple_of(sparse_alignment.max(4096));

        Ok(Self {
            api,
            instance,
            device,
            queue,
            cmd_pool,
            query_pool,
            general_slot,
            transfer_slots: [transfer_slot_0, transfer_slot_1],
            staging_pool: StagingPool::new(STAGING_POOL_MAX_BYTES),
            mem_props,
            timestamp_period_ns,
            supports_sparse_vmm: sparse_vmm_ready,
            supports_sparse_aliased: sparse_vmm_ready && supports_sparse_aliased,
            sparse_memory_type_bits,
            device_name,
            total_gpu_dispatches: 0,
            last_gpu_dispatch_ns: 0,
            direct_pinned_dma_transfers: 0,
            staged_h2d_transfers: 0,
            staged_d2h_transfers: 0,
        })
    }

    pub(crate) fn memory_heaps(&self) -> Vec<VulkanHeapInfo> {
        let count = (self.mem_props.memory_heap_count as usize).min(16);
        (0..count)
            .map(|i| {
                let h = self.mem_props.memory_heaps[i];
                VulkanHeapInfo {
                    index: i as u32,
                    size_bytes: h.size,
                    is_device_local: (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0,
                }
            })
            .collect()
    }

    pub(crate) fn memory_types(&self) -> Vec<VulkanMemoryTypeInfo> {
        let count = (self.mem_props.memory_type_count as usize).min(32);
        (0..count)
            .map(|i| {
                let t = self.mem_props.memory_types[i];
                VulkanMemoryTypeInfo {
                    index: i as u32,
                    heap_index: t.heap_index,
                    property_flags: t.property_flags,
                }
            })
            .collect()
    }

    pub(crate) fn staging_pool_stats(&self) -> StagingPoolStats {
        self.staging_pool.stats()
    }

    /// Allocates a real RX 590 GME device VRAM buffer with hardware 64-bit `bufferDeviceAddress`.
    ///
    /// Strictly prefers pure `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` **without** `HOST_VISIBLE_BIT`
    /// (Heap 0: 7.75 GiB full-speed GDDR5 on RX 590 GME) so allocations never exhaust the 256 MiB
    /// BAR2 aperture or spill to GTT. Falls back to `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`
    /// only if pure `DEVICE_LOCAL` is OOM (or on unified-memory devices), and never CPU-maps the
    /// device buffer so transfers always take the fast DMA + cached staging path.
    pub(crate) fn alloc_device_buffer(&self, requested_len: usize) -> Result<VulkanBuffer, String> {
        let candidates = [
            MemoryCandidate {
                required: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                forbidden: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                kind: BufferMemoryKind::DeviceLocalPure,
            },
            MemoryCandidate {
                required: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                    | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                forbidden: 0,
                kind: BufferMemoryKind::DeviceLocalHostVisible,
            },
        ];
        alloc_vk_buffer_raw(
            self.api,
            self.device,
            &self.mem_props,
            requested_len,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            true,
            false,
            &candidates,
        )
    }

    /// Allocates a pinned host-visible cached GTT buffer accessible directly by both CPU and
    /// RX 590 GME via `bufferDeviceAddress` (backing `cuMemHostAlloc` / `cuMemHostGetDevicePointer_v2`)
    /// and eligible for zero-extra-copy direct GPU DMA (`vkCmdCopyBuffer`).
    pub(crate) fn alloc_host_pinned_buffer(
        &self,
        requested_len: usize,
    ) -> Result<VulkanBuffer, String> {
        let candidates = [
            MemoryCandidate {
                required: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                    | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                forbidden: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                kind: BufferMemoryKind::HostCachedGtt,
            },
            MemoryCandidate {
                required: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                    | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                forbidden: 0,
                kind: BufferMemoryKind::HostCachedGtt,
            },
            MemoryCandidate {
                required: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                forbidden: 0,
                kind: BufferMemoryKind::HostCoherentGtt,
            },
        ];
        alloc_vk_buffer_raw(
            self.api,
            self.device,
            &self.mem_props,
            requested_len,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            true,
            true,
            &candidates,
        )
    }

    pub(crate) fn destroy_buffer(&self, buf: VulkanBuffer) {
        destroy_vk_buffer_raw(self.api, self.device, buf);
    }

    /// Creates a real sparse-resident `VkBuffer` (`SPARSE_BINDING | SPARSE_RESIDENCY | BDA`)
    /// with a contiguous 64-bit GPU VA for `cuMemAddressReserve`.
    pub(crate) fn create_sparse_buffer(&self, size: u64) -> Result<VulkanSparseBuffer, String> {
        if !self.supports_sparse_vmm {
            return Err("Vulkan sparse VMM not supported on device".to_string());
        }
        if size == 0 {
            return Err("zero-length sparse buffer reservation".to_string());
        }
        let mut flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
        if self.supports_sparse_aliased {
            flags |= VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
        }
        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags,
            size,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        // SAFETY: `self.device` and `bci` are valid Vulkan 1.2 arguments.
        let rc = unsafe { (self.api.create_buffer)(self.device, &bci, ptr::null(), &mut buffer) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateBuffer(sparse, {size}) failed: {rc}"));
        }
        let mut req = VkMemoryRequirements::default();
        // SAFETY: `buffer` was just created on `self.device`.
        unsafe { (self.api.get_buffer_memory_requirements)(self.device, buffer, &mut req) };
        let bdai = VkBufferDeviceAddressInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            p_next: ptr::null(),
            buffer,
        };
        // SAFETY: `buffer` was created with `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`.
        let device_address = unsafe { (self.api.get_buffer_device_address)(self.device, &bdai) };
        if device_address == 0 {
            // SAFETY: Cleaning up buffer on invalid device address.
            unsafe { (self.api.destroy_buffer)(self.device, buffer, ptr::null()) };
            return Err("vkGetBufferDeviceAddress(sparse) returned 0".to_string());
        }
        if !crate::vmm::VMM_GRANULARITY.is_multiple_of(req.alignment.max(4096)) {
            // SAFETY: Cleaning up sparse buffer if alignment exceeds VMM granularity.
            unsafe { (self.api.destroy_buffer)(self.device, buffer, ptr::null()) };
            return Err("sparse buffer alignment exceeds VMM granularity".to_string());
        }
        Ok(VulkanSparseBuffer {
            buffer,
            size,
            device_address,
        })
    }

    pub(crate) fn destroy_sparse_buffer(&self, buf: VulkanSparseBuffer) {
        // SAFETY: Caller synchronized GPU work and unmapped ranges before destroying sparse buffer.
        unsafe { (self.api.destroy_buffer)(self.device, buf.buffer, ptr::null()) };
    }

    /// Allocates physical `VkDeviceMemory` suitable for sparse VMM binding (`cuMemCreate`).
    pub(crate) fn alloc_vmm_device_memory(&self, size: u64) -> Result<VmmDeviceMemory, String> {
        if !self.supports_sparse_vmm {
            return Err("Vulkan sparse VMM not supported on device".to_string());
        }
        let candidates = [
            MemoryCandidate {
                required: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                forbidden: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                kind: BufferMemoryKind::DeviceLocalPure,
            },
            MemoryCandidate {
                required: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                    | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                forbidden: 0,
                kind: BufferMemoryKind::DeviceLocalHostVisible,
            },
        ];
        let flags_info = VkMemoryAllocateFlagsInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        for cand in candidates {
            if let Some(mt_idx) = find_memory_type_in_props(
                &self.mem_props,
                self.sparse_memory_type_bits,
                cand.required,
                cand.forbidden,
            ) {
                let mai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: (&flags_info as *const VkMemoryAllocateFlagsInfo).cast(),
                    allocation_size: size,
                    memory_type_index: mt_idx,
                };
                let mut memory: VkDeviceMemory = 0;
                // SAFETY: `mai` uses verified sparse memory type index and BDA flag.
                let rc = unsafe {
                    (self.api.allocate_memory)(self.device, &mai, ptr::null(), &mut memory)
                };
                if rc == VK_SUCCESS {
                    return Ok(VmmDeviceMemory {
                        memory,
                        memory_kind: cand.kind,
                    });
                }
            }
        }
        Err("vkAllocateMemory(VMM) failed (OOM)".to_string())
    }

    pub(crate) fn free_vmm_device_memory(&self, mem: VmmDeviceMemory) {
        // SAFETY: Caller verified `user_refcount == 0 && active_mappings == 0` and queue idle.
        unsafe { (self.api.free_memory)(self.device, mem.memory, ptr::null()) };
    }

    /// Binds (`memory != 0`) or unbinds (`memory == 0`) a range of a sparse `VkBuffer` via
    /// `vkQueueBindSparse` with a fence wait so page tables are committed before return.
    pub(crate) fn queue_bind_sparse_buffer(
        &self,
        buffer: VkBuffer,
        resource_offset: u64,
        size: u64,
        memory: VkDeviceMemory,
        memory_offset: u64,
    ) -> Result<(), String> {
        let bind = VkSparseMemoryBind {
            resource_offset,
            size,
            memory,
            memory_offset,
            flags: 0,
        };
        let buf_bind = VkSparseBufferMemoryBindInfo {
            buffer,
            bind_count: 1,
            p_binds: &bind,
        };
        let info = VkBindSparseInfo {
            s_type: VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            buffer_bind_count: 1,
            p_buffer_binds: &buf_bind,
            image_opaque_bind_count: 0,
            p_image_opaque_binds: ptr::null(),
            image_bind_count: 0,
            p_image_binds: ptr::null(),
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        let fence = self.general_slot.fence;
        // SAFETY: `general_slot` is idle before acquiring under runtime Mutex.
        let rc = unsafe { (self.api.reset_fences)(self.device, 1, &fence) };
        if rc != VK_SUCCESS {
            return Err(format!("vkResetFences(sparse) failed: {rc}"));
        }
        // SAFETY: `info` points to stack-live `buf_bind` and `bind` for `vkQueueBindSparse`.
        let rc = unsafe { (self.api.queue_bind_sparse)(self.queue, 1, &info, fence) };
        if rc != VK_SUCCESS {
            return Err(format!("vkQueueBindSparse failed: {rc}"));
        }
        wait_slot(self.api, self.device, self.general_slot)
    }

    /// Synchronizes the queue and releases every cached staging buffer held in the pool.
    pub(crate) fn destroy_staging_pool(&mut self) {
        let _ = self.synchronize();
        self.staging_pool.destroy_all(self.api, self.device);
    }

    pub(crate) fn create_pipeline(
        &self,
        spirv_words: &[u32],
        push_constant_size: u32,
        spec_lds_dwords: Option<u32>,
    ) -> Result<VulkanComputePipeline, String> {
        let sm_ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: std::mem::size_of_val(spirv_words),
            p_code: spirv_words.as_ptr(),
        };
        let mut shader_module: VkShaderModule = 0;
        // SAFETY: `spirv_words` is valid aligned SPIR-V bytecode and `device` is valid.
        let rc = unsafe {
            (self.api.create_shader_module)(self.device, &sm_ci, ptr::null(), &mut shader_module)
        };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateShaderModule failed: {rc}"));
        }

        let pc_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: push_constant_size,
        };
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 0,
            p_set_layouts: ptr::null(),
            push_constant_range_count: if push_constant_size > 0 { 1 } else { 0 },
            p_push_constant_ranges: if push_constant_size > 0 {
                &pc_range
            } else {
                ptr::null()
            },
        };
        let mut layout: VkPipelineLayout = 0;
        // SAFETY: `pl_ci` and `pc_range` live for the duration of this call.
        let rc = unsafe {
            (self.api.create_pipeline_layout)(self.device, &pl_ci, ptr::null(), &mut layout)
        };
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up shader module on layout creation failure.
            unsafe { (self.api.destroy_shader_module)(self.device, shader_module, ptr::null()) };
            return Err(format!("vkCreatePipelineLayout failed: {rc}"));
        }

        let spec_entry = VkSpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: std::mem::size_of::<u32>(),
        };
        let spec_val = spec_lds_dwords.unwrap_or(0);
        let spec_info = VkSpecializationInfo {
            map_entry_count: 1,
            p_map_entries: &spec_entry,
            data_size: std::mem::size_of::<u32>(),
            p_data: (&spec_val as *const u32).cast(),
        };
        let stage = VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: shader_module,
            p_name: c"main".as_ptr(),
            p_specialization_info: if spec_lds_dwords.is_some() {
                (&spec_info as *const VkSpecializationInfo).cast()
            } else {
                ptr::null()
            },
        };
        let cp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage,
            layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = 0;
        // SAFETY: `cp_ci` references valid `shader_module` and `layout`.
        let rc = unsafe {
            (self.api.create_compute_pipelines)(
                self.device,
                0,
                1,
                &cp_ci,
                ptr::null(),
                &mut pipeline,
            )
        };
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up layout and shader module on pipeline creation failure.
            unsafe {
                (self.api.destroy_pipeline_layout)(self.device, layout, ptr::null());
                (self.api.destroy_shader_module)(self.device, shader_module, ptr::null());
            }
            return Err(format!("vkCreateComputePipelines failed: {rc}"));
        }

        Ok(VulkanComputePipeline {
            shader_module,
            layout,
            pipeline,
            push_constant_size,
        })
    }

    pub(crate) fn destroy_pipeline(&self, pipe: VulkanComputePipeline) {
        // SAFETY: Caller synchronized GPU queue before destroying pipelines.
        unsafe {
            (self.api.destroy_pipeline)(self.device, pipe.pipeline, ptr::null());
            (self.api.destroy_pipeline_layout)(self.device, pipe.layout, ptr::null());
            (self.api.destroy_shader_module)(self.device, pipe.shader_module, ptr::null());
        }
    }

    fn submit_one_shot<F>(&self, record: F) -> Result<(), String>
    where
        F: FnOnce(VkCommandBuffer),
    {
        record_and_submit_slot(self.api, self.device, self.queue, self.general_slot, record)?;
        wait_slot(self.api, self.device, self.general_slot)
    }

    /// Executes a real compiled SPIR-V 1.5 compute shader on the RX 590 GME GPU,
    /// returning the measured GPU hardware execution time in nanoseconds.
    pub(crate) fn dispatch_compute(
        &mut self,
        pipe: &VulkanComputePipeline,
        push_constants: &[u8],
        grid: [u32; 3],
    ) -> Result<u64, String> {
        let api = self.api;
        let qpool = self.query_pool;
        self.submit_one_shot(|cmd| {
            // SAFETY: `cmd` is in recording state, `qpool` and `pipe` belong to `self.device`.
            unsafe {
                (api.cmd_reset_query_pool)(cmd, qpool, 0, 2);
                (api.cmd_write_timestamp)(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
                (api.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                if !push_constants.is_empty() {
                    (api.cmd_push_constants)(
                        cmd,
                        pipe.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        push_constants.len() as u32,
                        push_constants.as_ptr().cast(),
                    );
                }
                (api.cmd_dispatch)(cmd, grid[0], grid[1], grid[2]);
                emit_post_compute_barrier(api, cmd);
                (api.cmd_write_timestamp)(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            }
        })?;

        let mut timestamps = [0u64; 2];
        // SAFETY: `timestamps` has capacity for two `u64` query results.
        let rc = unsafe {
            (self.api.get_query_pool_results)(
                self.device,
                self.query_pool,
                0,
                2,
                std::mem::size_of_val(&timestamps),
                timestamps.as_mut_ptr().cast(),
                std::mem::size_of::<u64>() as u64,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        let elapsed_ns = if rc == VK_SUCCESS && timestamps[1] >= timestamps[0] {
            ((timestamps[1] - timestamps[0]) as f64 * f64::from(self.timestamp_period_ns)) as u64
        } else {
            0
        };
        self.total_gpu_dispatches += 1;
        self.last_gpu_dispatch_ns = elapsed_ns;
        Ok(elapsed_ns)
    }

    /// Uploads `byte_count` bytes from pageable host memory `src_host` into `dst` at `dst_offset`.
    ///
    /// - If `dst` is itself a `HOST_CACHED` pinned buffer, performs a synchronized overlap-safe copy.
    /// - For `DEVICE_LOCAL` VRAM buffers `<= 4 MiB`, copies via a single reusable cached GTT staging
    ///   buffer + `vkCmdCopyBuffer` + full post-transfer barrier.
    /// - For `DEVICE_LOCAL` VRAM buffers `> 4 MiB`, pipelines CPU `memcpy` and GPU PCIe DMA using
    ///   ping-pong double-buffered cached GTT staging slots (`4 MiB` / `8 MiB` chunks).
    ///
    /// # Safety
    /// Caller guarantees `src_host` is readable for `byte_count` bytes.
    pub(crate) unsafe fn upload_host_to_device(
        &mut self,
        dst: VkBufferView,
        dst_offset: u64,
        src_host: *const u8,
        byte_count: usize,
    ) -> Result<(), String> {
        if byte_count == 0 {
            return Ok(());
        }
        let end = dst_offset
            .checked_add(byte_count as u64)
            .ok_or_else(|| "H2D offset overflow".to_string())?;
        if end > dst.max_len {
            return Err("H2D range exceeds destination buffer length".to_string());
        }

        if dst.is_host_cached {
            self.synchronize()?;
            // SAFETY: `dst` is persistently mapped for `max_len` bytes, `end <= max_len`,
            // `src_host` is readable for `byte_count` bytes, and `ptr::copy` handles potential overlap.
            unsafe {
                ptr::copy(
                    src_host,
                    dst.mapped_ptr.add(dst_offset as usize),
                    byte_count,
                );
            }
            return Ok(());
        }

        let api = self.api;
        let device = self.device;
        let queue = self.queue;
        self.staged_h2d_transfers += 1;

        if byte_count <= STAGING_SINGLE_SHOT_MAX_BYTES {
            let staging = self
                .staging_pool
                .acquire(api, device, &self.mem_props, byte_count)?;
            // SAFETY: `staging.vk.mapped_ptr` is mapped for `staging.capacity >= byte_count` bytes
            // and is disjoint from caller's pageable `src_host`.
            unsafe {
                ptr::copy_nonoverlapping(src_host, staging.vk.mapped_ptr, byte_count);
            }
            let region = VkBufferCopy {
                src_offset: 0,
                dst_offset,
                size: byte_count as u64,
            };
            let staging_buf = staging.vk.buffer;
            let dst_buf = dst.buffer;
            let res = self.submit_one_shot(|cmd| {
                // SAFETY: Both `staging_buf` and `dst_buf` are valid buffers owned by `device`.
                unsafe {
                    (api.cmd_copy_buffer)(cmd, staging_buf, dst_buf, 1, &region);
                    emit_post_transfer_barrier(api, cmd);
                }
            });
            self.release_staging_after_res(staging, &res);
            return res;
        }

        // Ping-pong double-buffered streaming for large transfers (> 4 MiB).
        let chunk_size = STAGING_PINGPONG_CHUNK_BYTES;
        let s0 = self
            .staging_pool
            .acquire(api, device, &self.mem_props, chunk_size)?;
        let s1 = match self
            .staging_pool
            .acquire(api, device, &self.mem_props, chunk_size)
        {
            Ok(b) => b,
            Err(e) => {
                self.staging_pool.release(api, device, s0);
                return Err(e);
            }
        };
        let staging_ptrs = [s0.vk.mapped_ptr, s1.vk.mapped_ptr];
        let staging_bufs = [s0.vk.buffer, s1.vk.buffer];
        let slots = self.transfer_slots;
        let dst_buf = dst.buffer;

        let mut in_flight = [false; 2];
        let mut res: Result<(), String> = Ok(());
        let mut offset = 0usize;
        let mut chunk_idx = 0usize;

        while offset < byte_count {
            let slot = chunk_idx & 1;
            if in_flight[slot] {
                if let Err(e) = wait_slot(api, device, slots[slot]) {
                    res = Err(e);
                    in_flight[slot] = false;
                    break;
                }
                in_flight[slot] = false;
            }
            let this_len = (byte_count - offset).min(chunk_size);
            let is_last = offset + this_len == byte_count;
            // SAFETY: `src_host.add(offset)` is valid for `this_len` bytes, and `staging_ptrs[slot]`
            // is idle (fence waited) with capacity `>= chunk_size >= this_len`.
            unsafe {
                ptr::copy_nonoverlapping(src_host.add(offset), staging_ptrs[slot], this_len);
            }
            let region = VkBufferCopy {
                src_offset: 0,
                dst_offset: dst_offset + offset as u64,
                size: this_len as u64,
            };
            let sbuf = staging_bufs[slot];
            match record_and_submit_slot(api, device, queue, slots[slot], |cmd| {
                // SAFETY: `sbuf` and `dst_buf` remain alive until `wait_slot` completes below.
                unsafe {
                    (api.cmd_copy_buffer)(cmd, sbuf, dst_buf, 1, &region);
                    if is_last {
                        emit_post_transfer_barrier(api, cmd);
                    }
                }
            }) {
                Ok(()) => in_flight[slot] = true,
                Err(e) => {
                    res = Err(e);
                    break;
                }
            }
            offset += this_len;
            chunk_idx += 1;
        }

        // Always wait on every in-flight transfer fence before releasing staging buffers back to pool.
        for slot in 0..2 {
            if in_flight[slot]
                && let Err(e) = wait_slot(api, device, slots[slot])
                && res.is_ok()
            {
                res = Err(e);
            }
        }
        self.release_staging_after_res(s0, &res);
        self.release_staging_after_res(s1, &res);
        res
    }

    /// Downloads `byte_count` bytes from `src` at `src_offset` into pageable host memory `dst_host`.
    ///
    /// Eliminates the 0.05 GiB/s uncached BAR2 CPU-read cliff completely: GPU DMA (`vkCmdCopyBuffer`)
    /// copies from pure `DEVICE_LOCAL` VRAM into `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` GTT
    /// staging memory, and the CPU copies out of cached system RAM at full DDR4 bandwidth, with
    /// ping-pong double-buffering overlapping PCIe DMA and CPU `memcpy` for transfers `> 4 MiB`.
    ///
    /// # Safety
    /// Caller guarantees `dst_host` is writable for `byte_count` bytes.
    pub(crate) unsafe fn download_device_to_host(
        &mut self,
        src: VkBufferView,
        src_offset: u64,
        dst_host: *mut u8,
        byte_count: usize,
    ) -> Result<(), String> {
        if byte_count == 0 {
            return Ok(());
        }
        let end = src_offset
            .checked_add(byte_count as u64)
            .ok_or_else(|| "D2H offset overflow".to_string())?;
        if end > src.max_len {
            return Err("D2H range exceeds source buffer length".to_string());
        }

        if src.is_host_cached {
            self.synchronize()?;
            // SAFETY: `src` is persistently mapped cached GTT for `max_len` bytes,
            // `dst_host` is writable for `byte_count` bytes, and `ptr::copy` handles overlap.
            unsafe {
                ptr::copy(
                    src.mapped_ptr.add(src_offset as usize),
                    dst_host,
                    byte_count,
                );
            }
            return Ok(());
        }

        let api = self.api;
        let device = self.device;
        let queue = self.queue;
        self.staged_d2h_transfers += 1;

        if byte_count <= STAGING_SINGLE_SHOT_MAX_BYTES {
            let staging = self
                .staging_pool
                .acquire(api, device, &self.mem_props, byte_count)?;
            let region = VkBufferCopy {
                src_offset,
                dst_offset: 0,
                size: byte_count as u64,
            };
            let src_buf = src.buffer;
            let staging_buf = staging.vk.buffer;
            let res = self.submit_one_shot(|cmd| {
                // SAFETY: `src_buf` and `staging_buf` are valid buffers owned by `device`.
                unsafe {
                    (api.cmd_copy_buffer)(cmd, src_buf, staging_buf, 1, &region);
                    emit_d2h_staging_barrier(api, cmd);
                }
            });
            if res.is_ok() {
                // SAFETY: GPU DMA fence completed and `TRANSFER_WRITE -> HOST_READ` barrier ran;
                // `staging.vk.mapped_ptr` is cached coherent GTT with capacity `>= byte_count`.
                unsafe {
                    ptr::copy_nonoverlapping(staging.vk.mapped_ptr, dst_host, byte_count);
                }
            }
            self.release_staging_after_res(staging, &res);
            return res;
        }

        // Ping-pong double-buffered streaming for large D2H transfers (> 4 MiB).
        let chunk_size = STAGING_PINGPONG_CHUNK_BYTES;
        let s0 = self
            .staging_pool
            .acquire(api, device, &self.mem_props, chunk_size)?;
        let s1 = match self
            .staging_pool
            .acquire(api, device, &self.mem_props, chunk_size)
        {
            Ok(b) => b,
            Err(e) => {
                self.staging_pool.release(api, device, s0);
                return Err(e);
            }
        };
        let staging_ptrs = [s0.vk.mapped_ptr, s1.vk.mapped_ptr];
        let staging_bufs = [s0.vk.buffer, s1.vk.buffer];
        let slots = self.transfer_slots;
        let src_buf = src.buffer;

        let mut pending: [Option<(usize, usize)>; 2] = [None, None];
        let mut res: Result<(), String> = Ok(());
        let mut offset = 0usize;
        let mut chunk_idx = 0usize;

        while offset < byte_count {
            let slot = chunk_idx & 1;
            if let Some((prev_off, prev_len)) = pending[slot].take() {
                if let Err(e) = wait_slot(api, device, slots[slot]) {
                    res = Err(e);
                    break;
                }
                // SAFETY: `slots[slot]` completed with `TRANSFER_WRITE -> HOST_READ` barrier;
                // copying cached GTT chunk into caller's destination slice while the other slot
                // runs GPU DMA in parallel.
                unsafe {
                    ptr::copy_nonoverlapping(staging_ptrs[slot], dst_host.add(prev_off), prev_len);
                }
            }
            let this_len = (byte_count - offset).min(chunk_size);
            let region = VkBufferCopy {
                src_offset: src_offset + offset as u64,
                dst_offset: 0,
                size: this_len as u64,
            };
            let sbuf = staging_bufs[slot];
            match record_and_submit_slot(api, device, queue, slots[slot], |cmd| {
                // SAFETY: `src_buf` and `sbuf` remain alive until `wait_slot` completes below.
                unsafe {
                    (api.cmd_copy_buffer)(cmd, src_buf, sbuf, 1, &region);
                    emit_d2h_staging_barrier(api, cmd);
                }
            }) {
                Ok(()) => pending[slot] = Some((offset, this_len)),
                Err(e) => {
                    res = Err(e);
                    break;
                }
            }
            offset += this_len;
            chunk_idx += 1;
        }

        // Drain the final 1–2 in-flight slots in submission order so CPU memcpy of the
        // penultimate chunk overlaps with the GPU finishing the final chunk.
        let first_drain = chunk_idx & 1;
        for slot in [first_drain, 1 - first_drain] {
            if let Some((prev_off, prev_len)) = pending[slot].take() {
                match wait_slot(api, device, slots[slot]) {
                    Ok(()) if res.is_ok() => {
                        // SAFETY: Fence completed and `res.is_ok()`; `dst_host.add(prev_off)` is valid.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                staging_ptrs[slot],
                                dst_host.add(prev_off),
                                prev_len,
                            );
                        }
                    }
                    Ok(()) => {}
                    Err(e) => {
                        if res.is_ok() {
                            res = Err(e);
                        }
                    }
                }
            }
        }
        self.release_staging_after_res(s0, &res);
        self.release_staging_after_res(s1, &res);
        res
    }

    fn release_staging_after_res(&mut self, buf: StagingBuffer, res: &Result<(), String>) {
        if res.is_ok() || self.synchronize().is_ok() {
            self.staging_pool.release(self.api, self.device, buf);
        } else {
            self.staging_pool.current_bytes = self
                .staging_pool
                .current_bytes
                .saturating_sub(buf.vk.allocated_size);
            destroy_vk_buffer_raw(self.api, self.device, buf.vk);
        }
    }

    /// Executes a real GPU DMA buffer-to-buffer copy (`vkCmdCopyBuffer`) on RX 590 GME.
    ///
    /// Also safely handles overlapping intra-buffer copies via directional chunked staging
    /// bounce so Vulkan's non-overlapping `vkCmdCopyBuffer` precondition is never violated.
    pub(crate) fn gpu_copy_buffer(
        &mut self,
        src: VkBufferView,
        src_offset: u64,
        dst: VkBufferView,
        dst_offset: u64,
        byte_count: u64,
    ) -> Result<(), String> {
        if byte_count == 0 {
            return Ok(());
        }
        if src.buffer == dst.buffer {
            if src_offset == dst_offset {
                return Ok(());
            }
            let src_end = src_offset
                .checked_add(byte_count)
                .ok_or_else(|| "D2D src offset overflow".to_string())?;
            let dst_end = dst_offset
                .checked_add(byte_count)
                .ok_or_else(|| "D2D dst offset overflow".to_string())?;
            if src_offset < dst_end && dst_offset < src_end {
                return self.gpu_copy_overlapping_same_buffer(
                    src.buffer, src_offset, dst_offset, byte_count,
                );
            }
        }

        let api = self.api;
        let region = VkBufferCopy {
            src_offset,
            dst_offset,
            size: byte_count,
        };
        self.submit_one_shot(|cmd| {
            // SAFETY: `src.buffer` and `dst.buffer` are valid and non-overlapping for `region`.
            unsafe {
                (api.cmd_copy_buffer)(cmd, src.buffer, dst.buffer, 1, &region);
                emit_post_transfer_barrier(api, cmd);
            }
        })
    }

    /// Executes direct zero-extra-copy GPU DMA involving a registered pinned host buffer.
    pub(crate) fn gpu_copy_pinned_direct(
        &mut self,
        src: VkBufferView,
        src_offset: u64,
        dst: VkBufferView,
        dst_offset: u64,
        byte_count: u64,
    ) -> Result<(), String> {
        self.direct_pinned_dma_transfers += 1;
        self.gpu_copy_buffer(src, src_offset, dst, dst_offset, byte_count)
    }

    fn gpu_copy_overlapping_same_buffer(
        &mut self,
        buf: VkBuffer,
        src_offset: u64,
        dst_offset: u64,
        byte_count: u64,
    ) -> Result<(), String> {
        let api = self.api;
        let device = self.device;
        let chunk_size = (byte_count as usize).min(STAGING_PINGPONG_CHUNK_BYTES);
        let staging = self
            .staging_pool
            .acquire(api, device, &self.mem_props, chunk_size)?;
        let sbuf = staging.vk.buffer;
        let step = chunk_size as u64;
        let mut res = Ok(());

        if dst_offset < src_offset {
            // Shift left: copy chunks forward so unread source bytes are never overwritten.
            let mut done = 0u64;
            while done < byte_count {
                let len = (byte_count - done).min(step);
                let to_stage = VkBufferCopy {
                    src_offset: src_offset + done,
                    dst_offset: 0,
                    size: len,
                };
                let from_stage = VkBufferCopy {
                    src_offset: 0,
                    dst_offset: dst_offset + done,
                    size: len,
                };
                if let Err(e) = self.submit_one_shot(|cmd| {
                    // SAFETY: `buf` and `sbuf` are distinct buffers with an intermediate barrier.
                    unsafe {
                        (api.cmd_copy_buffer)(cmd, buf, sbuf, 1, &to_stage);
                        emit_post_transfer_barrier(api, cmd);
                        (api.cmd_copy_buffer)(cmd, sbuf, buf, 1, &from_stage);
                        emit_post_transfer_barrier(api, cmd);
                    }
                }) {
                    res = Err(e);
                    break;
                }
                done += len;
            }
        } else {
            // Shift right: copy chunks backward from the end so unread source bytes stay intact.
            let mut remaining = byte_count;
            while remaining > 0 {
                let len = remaining.min(step);
                let chunk_off = remaining - len;
                let to_stage = VkBufferCopy {
                    src_offset: src_offset + chunk_off,
                    dst_offset: 0,
                    size: len,
                };
                let from_stage = VkBufferCopy {
                    src_offset: 0,
                    dst_offset: dst_offset + chunk_off,
                    size: len,
                };
                if let Err(e) = self.submit_one_shot(|cmd| {
                    // SAFETY: `buf` and `sbuf` are distinct buffers with an intermediate barrier.
                    unsafe {
                        (api.cmd_copy_buffer)(cmd, buf, sbuf, 1, &to_stage);
                        emit_post_transfer_barrier(api, cmd);
                        (api.cmd_copy_buffer)(cmd, sbuf, buf, 1, &from_stage);
                        emit_post_transfer_barrier(api, cmd);
                    }
                }) {
                    res = Err(e);
                    break;
                }
                remaining -= len;
            }
        }

        self.staging_pool.release(api, device, staging);
        res
    }

    /// Executes a GPU-accelerated 8-bit memset on any `DEVICE_LOCAL` or pinned buffer without
    /// requiring CPU mapping of device memory. Uses `vkCmdFillBuffer` with replicated `u32`
    /// pattern for the 4-byte aligned bulk and cached staging copies for unaligned head/tail bytes
    /// in a single command submission.
    pub(crate) fn gpu_memset_d8(
        &mut self,
        dst: VkBufferView,
        dst_offset: u64,
        val: u8,
        count: usize,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let end = dst_offset
            .checked_add(count as u64)
            .ok_or_else(|| "MemsetD8 offset overflow".to_string())?;
        if end > dst.max_len {
            return Err("MemsetD8 range exceeds buffer length".to_string());
        }

        let rem_mod = (dst_offset % 4) as usize;
        let head_len = if rem_mod == 0 {
            0
        } else {
            (4 - rem_mod).min(count)
        };
        let aligned_start = dst_offset + head_len as u64;
        let after_head = count - head_len;
        let bulk_len = (after_head / 4) * 4;
        let tail_start = aligned_start + bulk_len as u64;
        let tail_len = after_head - bulk_len;
        let pat32 = u32::from_ne_bytes([val, val, val, val]);

        if bulk_len > 0 && head_len == 0 && tail_len == 0 {
            return self.gpu_fill_buffer_u32(dst, dst_offset, bulk_len as u64, pat32);
        }

        let api = self.api;
        let device = self.device;
        let dst_buf = dst.buffer;
        let stage_bytes = if bulk_len == 0 { count } else { 4 };
        let staging = self
            .staging_pool
            .acquire(api, device, &self.mem_props, stage_bytes)?;
        // SAFETY: `staging.vk.mapped_ptr` has capacity `>= stage_bytes`.
        unsafe {
            ptr::write_bytes(staging.vk.mapped_ptr, val, stage_bytes);
        }
        let sbuf = staging.vk.buffer;

        let res = if bulk_len == 0 {
            let region = VkBufferCopy {
                src_offset: 0,
                dst_offset,
                size: count as u64,
            };
            self.submit_one_shot(|cmd| {
                // SAFETY: `sbuf` and `dst_buf` are valid buffers owned by `device`.
                unsafe {
                    (api.cmd_copy_buffer)(cmd, sbuf, dst_buf, 1, &region);
                    emit_post_transfer_barrier(api, cmd);
                }
            })
        } else {
            self.submit_one_shot(|cmd| {
                // SAFETY: Head, bulk, and tail sub-ranges are strictly disjoint inside `dst_buf`.
                unsafe {
                    if head_len > 0 {
                        let head_reg = VkBufferCopy {
                            src_offset: 0,
                            dst_offset,
                            size: head_len as u64,
                        };
                        (api.cmd_copy_buffer)(cmd, sbuf, dst_buf, 1, &head_reg);
                    }
                    (api.cmd_fill_buffer)(cmd, dst_buf, aligned_start, bulk_len as u64, pat32);
                    if tail_len > 0 {
                        let tail_reg = VkBufferCopy {
                            src_offset: 0,
                            dst_offset: tail_start,
                            size: tail_len as u64,
                        };
                        (api.cmd_copy_buffer)(cmd, sbuf, dst_buf, 1, &tail_reg);
                    }
                    emit_post_transfer_barrier(api, cmd);
                }
            })
        };

        self.staging_pool.release(api, device, staging);
        res
    }

    /// Executes a GPU-accelerated 16-bit memset on any `DEVICE_LOCAL` or pinned buffer without
    /// requiring CPU mapping of device memory or host heap allocation.
    pub(crate) fn gpu_memset_d16(
        &mut self,
        dst: VkBufferView,
        dst_offset: u64,
        val: u16,
        count: usize,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        if !dst_offset.is_multiple_of(2) {
            return Err("MemsetD16 offset must be 2-byte aligned".to_string());
        }
        let bytes = count
            .checked_mul(2)
            .ok_or_else(|| "MemsetD16 size overflow".to_string())?;
        let end = dst_offset
            .checked_add(bytes as u64)
            .ok_or_else(|| "MemsetD16 offset overflow".to_string())?;
        if end > dst.max_len {
            return Err("MemsetD16 range exceeds buffer length".to_string());
        }

        let head_len = if dst_offset % 4 == 2 {
            2usize.min(bytes)
        } else {
            0
        };
        let aligned_start = dst_offset + head_len as u64;
        let after_head = bytes - head_len;
        let bulk_len = (after_head / 4) * 4;
        let tail_start = aligned_start + bulk_len as u64;
        let tail_len = after_head - bulk_len;
        let pat32 = u32::from(val) | (u32::from(val) << 16);

        if bulk_len > 0 && head_len == 0 && tail_len == 0 {
            return self.gpu_fill_buffer_u32(dst, dst_offset, bulk_len as u64, pat32);
        }

        let api = self.api;
        let device = self.device;
        let dst_buf = dst.buffer;
        let staging = self.staging_pool.acquire(api, device, &self.mem_props, 4)?;
        let pat_bytes = pat32.to_le_bytes();
        // SAFETY: `staging.vk.mapped_ptr` has capacity `>= 4` bytes.
        unsafe {
            ptr::copy_nonoverlapping(pat_bytes.as_ptr(), staging.vk.mapped_ptr, 4);
        }
        let sbuf = staging.vk.buffer;

        let res = if bulk_len == 0 {
            // `bytes` is either 2 or 4, and `pat_bytes` holds `[lo, hi, lo, hi]`.
            let region = VkBufferCopy {
                src_offset: 0,
                dst_offset,
                size: bytes as u64,
            };
            self.submit_one_shot(|cmd| {
                // SAFETY: `sbuf` and `dst_buf` are valid buffers owned by `device`.
                unsafe {
                    (api.cmd_copy_buffer)(cmd, sbuf, dst_buf, 1, &region);
                    emit_post_transfer_barrier(api, cmd);
                }
            })
        } else {
            self.submit_one_shot(|cmd| {
                // SAFETY: Head (0 or 2 B), 4B-aligned bulk, and tail (0 or 2 B) are strictly disjoint.
                unsafe {
                    if head_len > 0 {
                        let head_reg = VkBufferCopy {
                            src_offset: 0,
                            dst_offset,
                            size: head_len as u64,
                        };
                        (api.cmd_copy_buffer)(cmd, sbuf, dst_buf, 1, &head_reg);
                    }
                    (api.cmd_fill_buffer)(cmd, dst_buf, aligned_start, bulk_len as u64, pat32);
                    if tail_len > 0 {
                        let tail_reg = VkBufferCopy {
                            src_offset: 0,
                            dst_offset: tail_start,
                            size: tail_len as u64,
                        };
                        (api.cmd_copy_buffer)(cmd, sbuf, dst_buf, 1, &tail_reg);
                    }
                    emit_post_transfer_barrier(api, cmd);
                }
            })
        };

        self.staging_pool.release(api, device, staging);
        res
    }

    /// Executes a real GPU 32-bit fill (`vkCmdFillBuffer`) on RX 590 GME.
    pub(crate) fn gpu_fill_buffer_u32(
        &self,
        dst: VkBufferView,
        dst_offset: u64,
        byte_count: u64,
        pattern: u32,
    ) -> Result<(), String> {
        let api = self.api;
        self.submit_one_shot(|cmd| {
            // SAFETY: Caller verified 4-byte alignment and bounds on `dst.buffer`.
            unsafe {
                (api.cmd_fill_buffer)(cmd, dst.buffer, dst_offset, byte_count, pattern);
                emit_post_transfer_barrier(api, cmd);
            }
        })
    }

    /// Reads the live GPU hardware timestamp (in nanoseconds) on the compute queue.
    pub(crate) fn query_gpu_timestamp_ns(&self) -> Result<u64, String> {
        let api = self.api;
        let qpool = self.query_pool;
        self.submit_one_shot(|cmd| {
            // SAFETY: `qpool` has 2 timestamp slots owned by `self.device`.
            unsafe {
                (api.cmd_reset_query_pool)(cmd, qpool, 0, 1);
                (api.cmd_write_timestamp)(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
            }
        })?;
        let mut ts = 0u64;
        // SAFETY: `ts` is a valid writable `u64` output slot.
        let rc = unsafe {
            (self.api.get_query_pool_results)(
                self.device,
                self.query_pool,
                0,
                1,
                std::mem::size_of::<u64>(),
                (&mut ts as *mut u64).cast(),
                std::mem::size_of::<u64>() as u64,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        if rc != VK_SUCCESS {
            return Err(format!("vkGetQueryPoolResults timestamp failed: {rc}"));
        }
        Ok((ts as f64 * f64::from(self.timestamp_period_ns)) as u64)
    }

    pub(crate) fn synchronize(&self) -> Result<(), String> {
        // SAFETY: `self.queue` is a valid queue handle on `self.device`.
        let rc = unsafe { (self.api.queue_wait_idle)(self.queue) };
        if rc != VK_SUCCESS {
            return Err(format!("vkQueueWaitIdle failed: {rc}"));
        }
        Ok(())
    }
}

impl Drop for DevelopmentVulkanComputeBackend {
    fn drop(&mut self) {
        // SAFETY: Wait for all GPU operations to complete before tearing down staging buffers,
        // command slots, pools, logical device, and instance in strict reverse creation order.
        unsafe {
            let _ = (self.api.device_wait_idle)(self.device);
        }
        self.staging_pool.destroy_all(self.api, self.device);
        destroy_command_slot(self.api, self.device, self.cmd_pool, self.transfer_slots[1]);
        destroy_command_slot(self.api, self.device, self.cmd_pool, self.transfer_slots[0]);
        destroy_command_slot(self.api, self.device, self.cmd_pool, self.general_slot);
        // SAFETY: All child resources on `self.device` have been destroyed above.
        unsafe {
            (self.api.destroy_query_pool)(self.device, self.query_pool, ptr::null());
            (self.api.destroy_command_pool)(self.device, self.cmd_pool, ptr::null());
            (self.api.destroy_device)(self.device, ptr::null());
            (self.api.destroy_instance)(self.instance, ptr::null());
        }
    }
}

#[derive(Clone, Copy)]
struct MemoryCandidate {
    required: u32,
    forbidden: u32,
    kind: BufferMemoryKind,
}

fn find_memory_type_in_props(
    mem_props: &VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: u32,
    forbidden: u32,
) -> Option<u32> {
    let count = mem_props.memory_type_count.min(32);
    (0..count).find(|&i| {
        let flags = mem_props.memory_types[i as usize].property_flags;
        (type_bits & (1u32 << i)) != 0 && (flags & required) == required && (flags & forbidden) == 0
    })
}

fn probe_sparse_buffer_reqs(
    api: &VkApi,
    device: VkDevice,
    supports_aliased: bool,
) -> Option<(u32, u64)> {
    let mut flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
    if supports_aliased {
        flags |= VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
    }
    let bci = VkBufferCreateInfo {
        s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        p_next: ptr::null(),
        flags,
        size: 2 * 1024 * 1024,
        usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        sharing_mode: 0,
        queue_family_index_count: 0,
        p_queue_family_indices: ptr::null(),
    };
    let mut buffer: VkBuffer = 0;
    // SAFETY: `device` and `bci` are valid Vulkan 1.2 arguments.
    let rc = unsafe { (api.create_buffer)(device, &bci, ptr::null(), &mut buffer) };
    if rc != VK_SUCCESS {
        return None;
    }
    let mut req = VkMemoryRequirements::default();
    // SAFETY: `buffer` is valid on `device`.
    unsafe {
        (api.get_buffer_memory_requirements)(device, buffer, &mut req);
        (api.destroy_buffer)(device, buffer, ptr::null());
    }
    Some((req.memory_type_bits, req.alignment.max(4096)))
}

/// Probes whether the live Vulkan physical device matching `(vendor_id, device_id)` exposes
/// `sparseBinding`, `sparseResidencyBuffer`, and `VK_QUEUE_SPARSE_BINDING_BIT` on its compute queue.
pub(crate) fn probe_device_sparse_vmm(vendor_id: u16, device_id: u16) -> bool {
    let Ok(api) = vk_api() else {
        return false;
    };
    let app_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: ptr::null(),
        p_application_name: c"amdrive-vmm-probe".as_ptr(),
        application_version: 1,
        p_engine_name: c"amdrive".as_ptr(),
        engine_version: 1,
        api_version: VK_API_VERSION_1_2,
    };
    let inst_ci = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        p_application_info: &app_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: ptr::null(),
    };
    let mut instance: VkInstance = ptr::null_mut();
    // SAFETY: `inst_ci` is initialized.
    if unsafe { (api.create_instance)(&inst_ci, ptr::null(), &mut instance) } != VK_SUCCESS
        || instance.is_null()
    {
        return false;
    }
    let mut dev_count = 0u32;
    let mut supported = false;
    // SAFETY: Enumerating physical devices on `instance`.
    if unsafe { (api.enumerate_physical_devices)(instance, &mut dev_count, ptr::null_mut()) }
        == VK_SUCCESS
        && dev_count > 0
    {
        let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
        // SAFETY: `phys_devs` has `dev_count` slots.
        if unsafe {
            (api.enumerate_physical_devices)(instance, &mut dev_count, phys_devs.as_mut_ptr())
        } == VK_SUCCESS
        {
            for &phys in &phys_devs {
                let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
                // SAFETY: `phys` is valid.
                unsafe { (api.get_physical_device_properties)(phys, &mut props) };
                let exact_match = props.vendor_id == u32::from(vendor_id)
                    && props.device_id == u32::from(device_id);
                let amd_discrete = props.vendor_id == 0x1002
                    && props.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
                if exact_match || amd_discrete {
                    let mut phys_feats = VkPhysicalDeviceFeatures { f: [0; 55] };
                    let mut qf_count = 0u32;
                    // SAFETY: `phys` is valid.
                    unsafe {
                        (api.get_physical_device_features)(phys, &mut phys_feats);
                        (api.get_physical_device_queue_family_properties)(
                            phys,
                            &mut qf_count,
                            ptr::null_mut(),
                        );
                    }
                    let mut qf_props = vec![VkQueueFamilyProperties::default(); qf_count as usize];
                    // SAFETY: `qf_props` has `qf_count` entries.
                    unsafe {
                        (api.get_physical_device_queue_family_properties)(
                            phys,
                            &mut qf_count,
                            qf_props.as_mut_ptr(),
                        );
                    }
                    let has_queue = qf_props.iter().any(|q| {
                        (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0
                            && (q.queue_flags & VK_QUEUE_SPARSE_BINDING_BIT) != 0
                    });
                    supported = has_queue
                        && phys_feats.f[FEAT_IDX_SPARSE_BINDING] != 0
                        && phys_feats.f[FEAT_IDX_SPARSE_RESIDENCY_BUFFER] != 0;
                    if exact_match {
                        break;
                    }
                }
            }
        }
    }
    // SAFETY: Destroying temporary probe instance.
    unsafe { (api.destroy_instance)(instance, ptr::null()) };
    supported
}

#[allow(clippy::too_many_arguments)]
fn alloc_vk_buffer_raw(
    api: &VkApi,
    device: VkDevice,
    mem_props: &VkPhysicalDeviceMemoryProperties,
    requested_len: usize,
    usage: u32,
    need_bda: bool,
    map_host: bool,
    candidates: &[MemoryCandidate],
) -> Result<VulkanBuffer, String> {
    if requested_len == 0 {
        return Err("zero-length buffer allocation".to_string());
    }
    // Pad size up to 4-byte multiple so `vkCmdFillBuffer` works cleanly on any CUDA allocation.
    let alloc_bytes = ((requested_len as u64)
        .checked_add(3)
        .ok_or_else(|| "buffer size overflow".to_string())?)
        & !3;
    let bci = VkBufferCreateInfo {
        s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        size: alloc_bytes,
        usage,
        sharing_mode: 0,
        queue_family_index_count: 0,
        p_queue_family_indices: ptr::null(),
    };
    let mut buffer: VkBuffer = 0;
    // SAFETY: `device` and `bci` are valid Vulkan 1.2 arguments.
    let rc = unsafe { (api.create_buffer)(device, &bci, ptr::null(), &mut buffer) };
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateBuffer failed: {rc}"));
    }

    let mut req = VkMemoryRequirements::default();
    // SAFETY: `buffer` was just created on `device`.
    unsafe { (api.get_buffer_memory_requirements)(device, buffer, &mut req) };

    let flags_info = VkMemoryAllocateFlagsInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        p_next: ptr::null(),
        flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        device_mask: 0,
    };

    let mut memory: VkDeviceMemory = 0;
    let mut chosen_mt = 0u32;
    let mut chosen_kind = BufferMemoryKind::DeviceLocalPure;
    let mut allocated = false;
    for cand in candidates {
        if let Some(mt_idx) = find_memory_type_in_props(
            mem_props,
            req.memory_type_bits,
            cand.required,
            cand.forbidden,
        ) {
            let mai = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: if need_bda {
                    (&flags_info as *const VkMemoryAllocateFlagsInfo).cast()
                } else {
                    ptr::null()
                },
                allocation_size: req.size,
                memory_type_index: mt_idx,
            };
            // SAFETY: `mai` references valid memory type index and size from `req`.
            let rc = unsafe { (api.allocate_memory)(device, &mai, ptr::null(), &mut memory) };
            if rc == VK_SUCCESS {
                chosen_mt = mt_idx;
                chosen_kind = cand.kind;
                allocated = true;
                break;
            }
        }
    }
    if !allocated {
        // SAFETY: Releasing buffer after memory allocation failed.
        unsafe { (api.destroy_buffer)(device, buffer, ptr::null()) };
        return Err("vkAllocateMemory failed (OOM)".to_string());
    }

    // SAFETY: `memory` was allocated with `req.size` and compatible memory type for `buffer`.
    let rc = unsafe { (api.bind_buffer_memory)(device, buffer, memory, 0) };
    if rc != VK_SUCCESS {
        // SAFETY: Releasing memory and buffer on bind failure.
        unsafe {
            (api.free_memory)(device, memory, ptr::null());
            (api.destroy_buffer)(device, buffer, ptr::null());
        }
        return Err(format!("vkBindBufferMemory failed: {rc}"));
    }

    let device_address = if need_bda {
        let bdai = VkBufferDeviceAddressInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            p_next: ptr::null(),
            buffer,
        };
        // SAFETY: `buffer` was created with `SHADER_DEVICE_ADDRESS_BIT` and bound to memory with
        // `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`.
        let addr = unsafe { (api.get_buffer_device_address)(device, &bdai) };
        if addr == 0 {
            // SAFETY: Releasing memory and buffer on invalid device address.
            unsafe {
                (api.free_memory)(device, memory, ptr::null());
                (api.destroy_buffer)(device, buffer, ptr::null());
            }
            return Err("vkGetBufferDeviceAddress returned 0".to_string());
        }
        addr
    } else {
        0
    };

    let mapped_ptr = if map_host {
        let mut mapped: *mut c_void = ptr::null_mut();
        // SAFETY: Host-mapped allocations exclusively select `HOST_VISIBLE` memory types.
        let rc = unsafe { (api.map_memory)(device, memory, 0, alloc_bytes, 0, &mut mapped) };
        if rc != VK_SUCCESS || mapped.is_null() {
            // SAFETY: Releasing memory and buffer on map failure.
            unsafe {
                (api.free_memory)(device, memory, ptr::null());
                (api.destroy_buffer)(device, buffer, ptr::null());
            }
            return Err(format!("vkMapMemory failed: {rc}"));
        }
        mapped.cast::<u8>()
    } else {
        ptr::null_mut()
    };

    Ok(VulkanBuffer {
        buffer,
        memory,
        device_address,
        mapped_ptr,
        requested_len,
        allocated_size: req.size,
        memory_type_index: chosen_mt,
        memory_kind: chosen_kind,
    })
}

fn alloc_staging_vk_buffer(
    api: &VkApi,
    device: VkDevice,
    mem_props: &VkPhysicalDeviceMemoryProperties,
    capacity: usize,
) -> Result<VulkanBuffer, String> {
    let candidates = [
        MemoryCandidate {
            required: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            forbidden: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            kind: BufferMemoryKind::HostCachedGtt,
        },
        MemoryCandidate {
            required: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            forbidden: 0,
            kind: BufferMemoryKind::HostCachedGtt,
        },
        MemoryCandidate {
            required: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            forbidden: 0,
            kind: BufferMemoryKind::HostCoherentGtt,
        },
    ];
    alloc_vk_buffer_raw(
        api,
        device,
        mem_props,
        capacity,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        false,
        true,
        &candidates,
    )
}

fn destroy_vk_buffer_raw(api: &VkApi, device: VkDevice, buf: VulkanBuffer) {
    // SAFETY: Caller synchronized GPU work referencing `buf`; `unmap_memory` is invoked only if
    // `buf` was mapped (`!buf.mapped_ptr.is_null()`), followed by buffer and memory teardown.
    unsafe {
        if !buf.mapped_ptr.is_null() {
            (api.unmap_memory)(device, buf.memory);
        }
        (api.destroy_buffer)(device, buf.buffer, ptr::null());
        (api.free_memory)(device, buf.memory, ptr::null());
    }
}

fn create_command_slot(
    api: &VkApi,
    device: VkDevice,
    cmd_pool: VkCommandPool,
) -> Result<CommandSlot, String> {
    let cb_ai = VkCommandBufferAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        p_next: ptr::null(),
        command_pool: cmd_pool,
        level: 0,
        command_buffer_count: 1,
    };
    let mut cmd: VkCommandBuffer = ptr::null_mut();
    // SAFETY: `device` and `cmd_pool` are valid Vulkan handles.
    let rc = unsafe { (api.allocate_command_buffers)(device, &cb_ai, &mut cmd) };
    if rc != VK_SUCCESS {
        return Err(format!("vkAllocateCommandBuffers failed: {rc}"));
    }

    let fci = VkFenceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
    };
    let mut fence: VkFence = 0;
    // SAFETY: `device` is valid and `fci` is initialized.
    let rc = unsafe { (api.create_fence)(device, &fci, ptr::null(), &mut fence) };
    if rc != VK_SUCCESS {
        // SAFETY: Freeing allocated command buffer on fence creation failure.
        unsafe { (api.free_command_buffers)(device, cmd_pool, 1, &cmd) };
        return Err(format!("vkCreateFence failed: {rc}"));
    }

    Ok(CommandSlot { cmd, fence })
}

fn destroy_command_slot(api: &VkApi, device: VkDevice, cmd_pool: VkCommandPool, slot: CommandSlot) {
    // SAFETY: Caller waited for device idle before destroying command slot resources.
    unsafe {
        (api.destroy_fence)(device, slot.fence, ptr::null());
        (api.free_command_buffers)(device, cmd_pool, 1, &slot.cmd);
    }
}

fn record_and_submit_slot<F>(
    api: &VkApi,
    device: VkDevice,
    queue: VkQueue,
    slot: CommandSlot,
    record: F,
) -> Result<(), String>
where
    F: FnOnce(VkCommandBuffer),
{
    // SAFETY: Caller guarantees `slot` is not currently in flight on the GPU.
    let rc = unsafe { (api.reset_fences)(device, 1, &slot.fence) };
    if rc != VK_SUCCESS {
        return Err(format!("vkResetFences failed: {rc}"));
    }
    // SAFETY: `cmd_pool` was created with `VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT`.
    let rc = unsafe { (api.reset_command_buffer)(slot.cmd, 0) };
    if rc != VK_SUCCESS {
        return Err(format!("vkResetCommandBuffer failed: {rc}"));
    }

    let begin = VkCommandBufferBeginInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        p_next: ptr::null(),
        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        p_inheritance_info: ptr::null(),
    };
    // SAFETY: `slot.cmd` was freshly reset.
    let rc = unsafe { (api.begin_command_buffer)(slot.cmd, &begin) };
    if rc != VK_SUCCESS {
        return Err(format!("vkBeginCommandBuffer failed: {rc}"));
    }

    record(slot.cmd);

    // SAFETY: `slot.cmd` is in recording state.
    let rc = unsafe { (api.end_command_buffer)(slot.cmd) };
    if rc != VK_SUCCESS {
        return Err(format!("vkEndCommandBuffer failed: {rc}"));
    }

    let si = VkSubmitInfo {
        s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
        p_next: ptr::null(),
        wait_semaphore_count: 0,
        p_wait_semaphores: ptr::null(),
        p_wait_dst_stage_mask: ptr::null(),
        command_buffer_count: 1,
        p_command_buffers: &slot.cmd,
        signal_semaphore_count: 0,
        p_signal_semaphores: ptr::null(),
    };
    // SAFETY: `slot.cmd` is executable and `slot.fence` is unsignaled.
    let rc = unsafe { (api.queue_submit)(queue, 1, &si, slot.fence) };
    if rc != VK_SUCCESS {
        return Err(format!("vkQueueSubmit failed: {rc}"));
    }
    Ok(())
}

fn wait_slot(api: &VkApi, device: VkDevice, slot: CommandSlot) -> Result<(), String> {
    // SAFETY: `slot.fence` was submitted on `queue` and is waited with bounded timeout.
    let rc = unsafe { (api.wait_for_fences)(device, 1, &slot.fence, 1, FENCE_TIMEOUT_NS) };
    if rc != VK_SUCCESS {
        return Err(format!("vkWaitForFences failed: {rc}"));
    }
    Ok(())
}

/// Emits a `TRANSFER_WRITE -> HOST_READ` barrier for D2H staging buffers before CPU reads.
unsafe fn emit_d2h_staging_barrier(api: &VkApi, cmd: VkCommandBuffer) {
    let barrier = VkMemoryBarrier {
        s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        p_next: ptr::null(),
        src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
        dst_access_mask: VK_ACCESS_HOST_READ_BIT,
    };
    // SAFETY: Caller guarantees `cmd` is in recording state.
    unsafe {
        (api.cmd_pipeline_barrier)(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1,
            &barrier,
            0,
            ptr::null(),
            0,
            ptr::null(),
        );
    }
}

/// Emits a full `TRANSFER_WRITE -> {COMPUTE_SHADER, TRANSFER, HOST}` pipeline barrier so
/// subsequent shaders, transfers, and host readbacks never observe stale data.
unsafe fn emit_post_transfer_barrier(api: &VkApi, cmd: VkCommandBuffer) {
    let barrier = VkMemoryBarrier {
        s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        p_next: ptr::null(),
        src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
        dst_access_mask: VK_ACCESS_SHADER_READ_BIT
            | VK_ACCESS_SHADER_WRITE_BIT
            | VK_ACCESS_TRANSFER_READ_BIT
            | VK_ACCESS_TRANSFER_WRITE_BIT
            | VK_ACCESS_HOST_READ_BIT,
    };
    // SAFETY: Caller guarantees `cmd` is in recording state.
    unsafe {
        (api.cmd_pipeline_barrier)(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                | VK_PIPELINE_STAGE_TRANSFER_BIT
                | VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1,
            &barrier,
            0,
            ptr::null(),
            0,
            ptr::null(),
        );
    }
}

/// Emits a full `SHADER_WRITE -> {COMPUTE_SHADER, TRANSFER, HOST}` pipeline barrier so
/// subsequent dispatches, D2H/D2D transfers, and zero-copy pinned host reads see coherent results.
unsafe fn emit_post_compute_barrier(api: &VkApi, cmd: VkCommandBuffer) {
    let barrier = VkMemoryBarrier {
        s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        p_next: ptr::null(),
        src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
        dst_access_mask: VK_ACCESS_SHADER_READ_BIT
            | VK_ACCESS_SHADER_WRITE_BIT
            | VK_ACCESS_TRANSFER_READ_BIT
            | VK_ACCESS_TRANSFER_WRITE_BIT
            | VK_ACCESS_HOST_READ_BIT,
    };
    // SAFETY: Caller guarantees `cmd` is in recording state.
    unsafe {
        (api.cmd_pipeline_barrier)(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                | VK_PIPELINE_STAGE_TRANSFER_BIT
                | VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1,
            &barrier,
            0,
            ptr::null(),
            0,
            ptr::null(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_physical_device_properties_abi_layout_and_timestamp_period() {
        assert_eq!(std::mem::size_of::<VkPhysicalDeviceProperties>(), 824);
        assert_eq!(std::mem::align_of::<VkPhysicalDeviceProperties>(), 8);
        assert_eq!(
            std::mem::offset_of!(VkPhysicalDeviceProperties, limits_raw),
            296
        );
        assert_eq!(
            std::mem::offset_of!(VkPhysicalDeviceProperties, sparse_raw),
            800
        );
        assert_eq!(
            std::mem::offset_of!(VkPhysicalDeviceProperties, limits_raw)
                + LIMITS_OFFSET_TIMESTAMP_PERIOD,
            720
        );

        // Regression check against stack buffer overflow in vkGetPhysicalDeviceProperties
        // and accurate timestampPeriod extraction (40.0 ns on RX 590 GME RADV).
        let _sparse = probe_device_sparse_vmm(0x1002, 0x67df);
        if let Ok(vk) = DevelopmentVulkanComputeBackend::open(0x1002, 0x67df) {
            assert!(
                vk.timestamp_period_ns.is_finite()
                    && vk.timestamp_period_ns > 0.0
                    && vk.timestamp_period_ns < 1000.0,
                "unexpected timestamp_period_ns={}",
                vk.timestamp_period_ns
            );
            assert!(
                (vk.timestamp_period_ns - 40.0).abs() < 1e-3,
                "expected 40.0 ns timestampPeriod on RX 590 RADV, got {}",
                vk.timestamp_period_ns
            );
        }
    }
}
