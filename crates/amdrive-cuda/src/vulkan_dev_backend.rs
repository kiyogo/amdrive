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
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x1;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x4;
const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: u32 = 0x8;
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

// Verified live on RX 590 GME (`vkGetPhysicalDeviceFeatures2` on Polaris 10 RADV):
const FEAT_IDX_SHADER_FLOAT64: usize = 39;
const FEAT_IDX_SHADER_INT64: usize = 40;
const FEAT_IDX_SHADER_INT16: usize = 41;
const V11_FEAT_IDX_STORAGE_BUFFER_16BIT_ACCESS: usize = 0;
const V12_FEAT_IDX_STORAGE_BUFFER_8BIT_ACCESS: usize = 2;
const V12_FEAT_IDX_SHADER_BUFFER_INT64_ATOMICS: usize = 5;
const V12_FEAT_IDX_SHADER_INT8: usize = 8;
const V12_FEAT_IDX_BUFFER_DEVICE_ADDRESS: usize = 38;
const LIMITS_OFFSET_TIMESTAMP_PERIOD: usize = 428;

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

#[repr(C)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    limits_raw: [u8; 504],
    sparse_raw: [u8; 20],
}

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
    wait_for_fences: unsafe extern "C" fn(VkDevice, u32, *const VkFence, u32, u64) -> i32,
    queue_submit: unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> i32,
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
                wait_for_fences: load_sym(handle, c"vkWaitForFences")?,
                queue_submit: load_sym(handle, c"vkQueueSubmit")?,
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

/// Real RX 590 GME GPU buffer managed by Vulkan RADV (`VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`).
#[derive(Debug)]
pub(crate) struct VulkanBuffer {
    pub(crate) buffer: VkBuffer,
    pub(crate) memory: VkDeviceMemory,
    pub(crate) device_address: u64,
    mapped_ptr: *mut u8,
    requested_len: usize,
}

// SAFETY: `VulkanBuffer` is accessed exclusively while holding the global runtime Mutex.
unsafe impl Send for VulkanBuffer {}

impl VulkanBuffer {
    pub(crate) fn mapped_host_ptr(&self) -> *mut c_void {
        self.mapped_ptr.cast::<c_void>()
    }

    pub(crate) fn write_bytes(&mut self, offset: usize, src: &[u8]) -> Result<(), ()> {
        let end = offset.checked_add(src.len()).ok_or(())?;
        if end > self.requested_len {
            return Err(());
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `mapped_ptr` is a persistently mapped coherent buffer of at least `requested_len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.mapped_ptr.add(offset), src.len());
        }
        Ok(())
    }

    pub(crate) fn read_bytes(&self, offset: usize, dst: &mut [u8]) -> Result<(), ()> {
        let end = offset.checked_add(dst.len()).ok_or(())?;
        if end > self.requested_len {
            return Err(());
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `mapped_ptr` is valid and coherent for `requested_len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(self.mapped_ptr.add(offset), dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    pub(crate) fn memset_u8(&mut self, offset: usize, val: u8, count: usize) -> Result<(), ()> {
        let end = offset.checked_add(count).ok_or(())?;
        if end > self.requested_len {
            return Err(());
        }
        if count == 0 {
            return Ok(());
        }
        // SAFETY: `[offset..offset+count)` is within `requested_len`.
        unsafe {
            ptr::write_bytes(self.mapped_ptr.add(offset), val, count);
        }
        Ok(())
    }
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
    mem_props: VkPhysicalDeviceMemoryProperties,
    timestamp_period_ns: f32,
    pub(crate) device_name: String,
    pub(crate) total_gpu_dispatches: u64,
    pub(crate) last_gpu_dispatch_ns: u64,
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

        let mut feats = VkPhysicalDeviceFeatures { f: [0; 55] };
        feats.f[FEAT_IDX_SHADER_INT64] = 1;
        feats.f[FEAT_IDX_SHADER_FLOAT64] = 1;
        feats.f[FEAT_IDX_SHADER_INT16] = 1;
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
        let rc = unsafe { (api.create_query_pool)(device, &qp_ci, ptr::null(), &mut query_pool) };
        if rc != VK_SUCCESS {
            unsafe {
                (api.destroy_command_pool)(device, cmd_pool, ptr::null());
                (api.destroy_device)(device, ptr::null());
                (api.destroy_instance)(instance, ptr::null());
            }
            return Err(format!("vkCreateQueryPool failed: {rc}"));
        }

        Ok(Self {
            api,
            instance,
            device,
            queue,
            cmd_pool,
            query_pool,
            mem_props,
            timestamp_period_ns,
            device_name,
            total_gpu_dispatches: 0,
            last_gpu_dispatch_ns: 0,
        })
    }

    fn find_memory_type(&self, type_bits: u32, required: u32) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| {
            (type_bits & (1u32 << i)) != 0
                && (self.mem_props.memory_types[i as usize].property_flags & required) == required
        })
    }

    /// Allocates a real RX 590 GME Vulkan buffer with hardware 64-bit `bufferDeviceAddress`.
    /// Prefers `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (visible VRAM BAR), falling
    /// back to `HOST_VISIBLE | HOST_COHERENT` (GTT) when visible VRAM is full.
    pub(crate) fn alloc_buffer(&self, requested_len: usize) -> Result<VulkanBuffer, String> {
        self.alloc_buffer_with_candidates(
            requested_len,
            &[
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                    | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            ],
        )
    }

    /// Allocates a pinned host-visible GTT buffer accessible directly by both CPU and RX 590 GME
    /// via `bufferDeviceAddress` (backing `cuMemHostAlloc` / `cuMemHostGetDevicePointer_v2`).
    pub(crate) fn alloc_host_pinned_buffer(
        &self,
        requested_len: usize,
    ) -> Result<VulkanBuffer, String> {
        self.alloc_buffer_with_candidates(
            requested_len,
            &[
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                    | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            ],
        )
    }

    fn alloc_buffer_with_candidates(
        &self,
        requested_len: usize,
        candidates: &[u32],
    ) -> Result<VulkanBuffer, String> {
        if requested_len == 0 {
            return Err("zero-length buffer allocation".to_string());
        }
        // Pad size up to 4-byte multiple so `vkCmdFillBuffer` works on any CUDA allocation.
        let alloc_bytes = ((requested_len + 3) & !3) as u64;
        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: alloc_bytes,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        let rc = unsafe { (self.api.create_buffer)(self.device, &bci, ptr::null(), &mut buffer) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateBuffer failed: {rc}"));
        }

        let mut req = VkMemoryRequirements::default();
        unsafe { (self.api.get_buffer_memory_requirements)(self.device, buffer, &mut req) };

        let flags_info = VkMemoryAllocateFlagsInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };

        let mut memory: VkDeviceMemory = 0;
        let mut allocated = false;
        for &req_flags in candidates {
            if let Some(mt_idx) = self.find_memory_type(req.memory_type_bits, req_flags) {
                let mai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: (&flags_info as *const VkMemoryAllocateFlagsInfo).cast(),
                    allocation_size: req.size,
                    memory_type_index: mt_idx,
                };
                let rc = unsafe {
                    (self.api.allocate_memory)(self.device, &mai, ptr::null(), &mut memory)
                };
                if rc == VK_SUCCESS {
                    allocated = true;
                    break;
                }
            }
        }
        if !allocated {
            unsafe { (self.api.destroy_buffer)(self.device, buffer, ptr::null()) };
            return Err("vkAllocateMemory failed (OOM)".to_string());
        }

        let rc = unsafe { (self.api.bind_buffer_memory)(self.device, buffer, memory, 0) };
        if rc != VK_SUCCESS {
            unsafe {
                (self.api.free_memory)(self.device, memory, ptr::null());
                (self.api.destroy_buffer)(self.device, buffer, ptr::null());
            }
            return Err(format!("vkBindBufferMemory failed: {rc}"));
        }

        let bdai = VkBufferDeviceAddressInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            p_next: ptr::null(),
            buffer,
        };
        let device_address = unsafe { (self.api.get_buffer_device_address)(self.device, &bdai) };
        if device_address == 0 {
            unsafe {
                (self.api.free_memory)(self.device, memory, ptr::null());
                (self.api.destroy_buffer)(self.device, buffer, ptr::null());
            }
            return Err("vkGetBufferDeviceAddress returned 0".to_string());
        }

        let mut mapped: *mut c_void = ptr::null_mut();
        let rc =
            unsafe { (self.api.map_memory)(self.device, memory, 0, alloc_bytes, 0, &mut mapped) };
        if rc != VK_SUCCESS || mapped.is_null() {
            unsafe {
                (self.api.free_memory)(self.device, memory, ptr::null());
                (self.api.destroy_buffer)(self.device, buffer, ptr::null());
            }
            return Err(format!("vkMapMemory failed: {rc}"));
        }

        Ok(VulkanBuffer {
            buffer,
            memory,
            device_address,
            mapped_ptr: mapped.cast::<u8>(),
            requested_len,
        })
    }

    pub(crate) fn destroy_buffer(&self, buf: VulkanBuffer) {
        unsafe {
            (self.api.unmap_memory)(self.device, buf.memory);
            (self.api.destroy_buffer)(self.device, buf.buffer, ptr::null());
            (self.api.free_memory)(self.device, buf.memory, ptr::null());
        }
    }

    pub(crate) fn create_pipeline(
        &self,
        spirv_words: &[u32],
        push_constant_size: u32,
    ) -> Result<VulkanComputePipeline, String> {
        let sm_ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: std::mem::size_of_val(spirv_words),
            p_code: spirv_words.as_ptr(),
        };
        let mut shader_module: VkShaderModule = 0;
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
        let rc = unsafe {
            (self.api.create_pipeline_layout)(self.device, &pl_ci, ptr::null(), &mut layout)
        };
        if rc != VK_SUCCESS {
            unsafe { (self.api.destroy_shader_module)(self.device, shader_module, ptr::null()) };
            return Err(format!("vkCreatePipelineLayout failed: {rc}"));
        }

        let stage = VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: shader_module,
            p_name: c"main".as_ptr(),
            p_specialization_info: ptr::null(),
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
        let cb_ai = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: self.cmd_pool,
            level: 0,
            command_buffer_count: 1,
        };
        let mut cmd: VkCommandBuffer = ptr::null_mut();
        let rc = unsafe { (self.api.allocate_command_buffers)(self.device, &cb_ai, &mut cmd) };
        if rc != VK_SUCCESS {
            return Err(format!("vkAllocateCommandBuffers failed: {rc}"));
        }

        let begin = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        let rc = unsafe { (self.api.begin_command_buffer)(cmd, &begin) };
        if rc != VK_SUCCESS {
            unsafe { (self.api.free_command_buffers)(self.device, self.cmd_pool, 1, &cmd) };
            return Err(format!("vkBeginCommandBuffer failed: {rc}"));
        }

        record(cmd);

        let rc = unsafe { (self.api.end_command_buffer)(cmd) };
        if rc != VK_SUCCESS {
            unsafe { (self.api.free_command_buffers)(self.device, self.cmd_pool, 1, &cmd) };
            return Err(format!("vkEndCommandBuffer failed: {rc}"));
        }

        let fci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = 0;
        let rc = unsafe { (self.api.create_fence)(self.device, &fci, ptr::null(), &mut fence) };
        if rc != VK_SUCCESS {
            unsafe { (self.api.free_command_buffers)(self.device, self.cmd_pool, 1, &cmd) };
            return Err(format!("vkCreateFence failed: {rc}"));
        }

        let si = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        let submit_rc = unsafe { (self.api.queue_submit)(self.queue, 1, &si, fence) };
        let wait_rc = if submit_rc == VK_SUCCESS {
            unsafe { (self.api.wait_for_fences)(self.device, 1, &fence, 1, FENCE_TIMEOUT_NS) }
        } else {
            submit_rc
        };

        unsafe {
            (self.api.destroy_fence)(self.device, fence, ptr::null());
            (self.api.free_command_buffers)(self.device, self.cmd_pool, 1, &cmd);
        }

        if submit_rc != VK_SUCCESS {
            return Err(format!("vkQueueSubmit failed: {submit_rc}"));
        }
        if wait_rc != VK_SUCCESS {
            return Err(format!("vkWaitForFences failed: {wait_rc}"));
        }
        Ok(())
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
        self.submit_one_shot(|cmd| unsafe {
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
            let barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_TRANSFER_READ_BIT,
            };
            (api.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT
                    | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
            (api.cmd_write_timestamp)(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        })?;

        let mut timestamps = [0u64; 2];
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

    /// Executes a real GPU DMA buffer-to-buffer copy (`vkCmdCopyBuffer`) on RX 590 GME.
    pub(crate) fn gpu_copy_buffer(
        &self,
        src: &VulkanBuffer,
        src_offset: u64,
        dst: &VulkanBuffer,
        dst_offset: u64,
        byte_count: u64,
    ) -> Result<(), String> {
        let api = self.api;
        let region = VkBufferCopy {
            src_offset,
            dst_offset,
            size: byte_count,
        };
        self.submit_one_shot(|cmd| unsafe {
            (api.cmd_copy_buffer)(cmd, src.buffer, dst.buffer, 1, &region);
            let barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_TRANSFER_READ_BIT,
            };
            (api.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT
                    | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        })
    }

    /// Executes a real GPU 32-bit fill (`vkCmdFillBuffer`) on RX 590 GME.
    pub(crate) fn gpu_fill_buffer_u32(
        &self,
        dst: &VulkanBuffer,
        dst_offset: u64,
        byte_count: u64,
        pattern: u32,
    ) -> Result<(), String> {
        let api = self.api;
        self.submit_one_shot(|cmd| unsafe {
            (api.cmd_fill_buffer)(cmd, dst.buffer, dst_offset, byte_count, pattern);
            let barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_TRANSFER_READ_BIT,
            };
            (api.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT
                    | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        })
    }

    /// Reads the live GPU hardware timestamp (in nanoseconds) on the compute queue.
    pub(crate) fn query_gpu_timestamp_ns(&self) -> Result<u64, String> {
        let api = self.api;
        let qpool = self.query_pool;
        self.submit_one_shot(|cmd| unsafe {
            (api.cmd_reset_query_pool)(cmd, qpool, 0, 1);
            (api.cmd_write_timestamp)(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
        })?;
        let mut ts = 0u64;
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
        let rc = unsafe { (self.api.queue_wait_idle)(self.queue) };
        if rc != VK_SUCCESS {
            return Err(format!("vkQueueWaitIdle failed: {rc}"));
        }
        Ok(())
    }
}

impl Drop for DevelopmentVulkanComputeBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.device_wait_idle)(self.device);
            (self.api.destroy_query_pool)(self.device, self.query_pool, ptr::null());
            (self.api.destroy_command_pool)(self.device, self.cmd_pool, ptr::null());
            (self.api.destroy_device)(self.device, ptr::null());
            (self.api.destroy_instance)(self.instance, ptr::null());
        }
    }
}
