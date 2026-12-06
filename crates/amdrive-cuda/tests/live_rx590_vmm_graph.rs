//! Phase IV §11 live RX 590 GME CUDA Driver VMM test suite:
//! - Hardware Vulkan sparse binding + BDA (`vkQueueBindSparse`) verification
//! - `cuDeviceGetAttribute(VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)` & `cuGetProcAddress`
//! - `cuMemGetAllocationGranularity`, `cuMemAddressReserve`/`Free`, `cuMemCreate`/`Release`
//! - `cuMemMap`/`Unmap`, `cuMemSetAccess`/`GetAccess`, `cuMemGetAllocationPropertiesFromHandle`,
//!   `cuMemRetainAllocationHandle`
//! - Multi-chunk expandable contiguous VA across 2 MiB boundary + unmapped hole + aliasing
//! - Real PTX kernel read/write across multi-chunk sparse VMM VA (`STRICT PASS`)
//! - Refcounting (release while mapped), access permissions (`NONE`/`READ`/`READWRITE`),
//!   overlap/alignment/invalid-handle/context-isolation/OOM enforcement & clean teardown.

use amdrive_cuda::abi::*;
use amdrive_cuda::*;
use amdrive_validation::compare_strict;
use std::ffi::c_void;
use std::ptr;

const VMM_ADD_PTX: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_61\n",
    ".address_size 64\n",
    ".visible .entry vmm_add_const_i32(\n",
    "    .param .u64 p_buf,\n",
    "    .param .u32 p_add,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<7>;\n",
    "    .reg .u64 %rd<4>;\n",
    "    ld.param.u64 %rd1, [p_buf];\n",
    "    ld.param.u32 %r1, [p_add];\n",
    "    ld.param.u32 %r2, [p_n];\n",
    "    mov.u32 %r3, %ctaid.x;\n",
    "    mov.u32 %r4, %ntid.x;\n",
    "    mov.u32 %r5, %tid.x;\n",
    "    mad.lo.u32 %r3, %r3, %r4, %r5;\n",
    "    setp.ge.u32 %p1, %r3, %r2;\n",
    "    @%p1 bra L_DONE;\n",
    "    cvta.to.global.u64 %rd2, %rd1;\n",
    "    mul.wide.u32 %rd3, %r3, 4;\n",
    "    add.u64 %rd2, %rd2, %rd3;\n",
    "    ld.global.u32 %r6, [%rd2];\n",
    "    add.s32 %r6, %r6, %r1;\n",
    "    st.global.u32 [%rd2], %r6;\n",
    "L_DONE:\n",
    "    ret;\n",
    "}\n\0"
)
.as_bytes();

fn default_vmm_prop(dev: CUdevice) -> CUmemAllocationProp {
    CUmemAllocationProp {
        type_: CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: CU_MEM_HANDLE_TYPE_NONE,
        location: CUmemLocation {
            type_: CU_MEM_LOCATION_TYPE_DEVICE,
            id: dev,
        },
        win32HandleMetaData: ptr::null_mut(),
        allocFlags: CUmemAllocationPropAllocFlags::default(),
    }
}

#[test]
fn driver_vmm_live_rx590_sparse_mapping_kernel_and_validation() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut count = 0;
    assert_eq!(
        unsafe { cuDeviceGetCount(&mut count) },
        CUresult::CUDA_SUCCESS
    );
    if count == 0 {
        return;
    }

    let mut dev: CUdevice = -1;
    assert_eq!(unsafe { cuDeviceGet(&mut dev, 0) }, CUresult::CUDA_SUCCESS);

    // 1. Device attributes & cuGetProcAddress for all 11 VMM symbols
    let mut vmm_supported = 0;
    assert_eq!(
        unsafe {
            cuDeviceGetAttribute(
                &mut vmm_supported,
                CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                dev,
            )
        },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        vmm_supported, 1,
        "RX 590 GME RADV must expose real sparse VMM support"
    );

    let mut pools_supported = 0;
    assert_eq!(
        unsafe {
            cuDeviceGetAttribute(
                &mut pools_supported,
                CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
                dev,
            )
        },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(pools_supported, 1);

    for sym in [
        c"cuMemGetAllocationGranularity",
        c"cuMemAddressReserve",
        c"cuMemAddressFree",
        c"cuMemCreate",
        c"cuMemRelease",
        c"cuMemMap",
        c"cuMemUnmap",
        c"cuMemSetAccess",
        c"cuMemGetAccess",
        c"cuMemGetAllocationPropertiesFromHandle",
        c"cuMemRetainAllocationHandle",
    ] {
        let mut pfn: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { cuGetProcAddress(sym.as_ptr(), &mut pfn, 11000, 0) },
            CUresult::CUDA_SUCCESS,
            "missing VMM symbol in cuGetProcAddress: {:?}",
            sym
        );
        assert!(!pfn.is_null());
    }

    // 2. Granularity validation
    let prop = default_vmm_prop(dev);
    let mut min_gran = 0usize;
    let mut rec_gran = 0usize;
    assert_eq!(
        unsafe {
            cuMemGetAllocationGranularity(&mut min_gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        unsafe {
            cuMemGetAllocationGranularity(
                &mut rec_gran,
                &prop,
                CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(min_gran, 2 * 1024 * 1024);
    assert_eq!(rec_gran, 2 * 1024 * 1024);

    let mut bad_prop = prop;
    bad_prop.type_ = CU_MEM_ALLOCATION_TYPE_MANAGED;
    assert_eq!(
        unsafe {
            cuMemGetAllocationGranularity(
                &mut min_gran,
                &bad_prop,
                CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        },
        CUresult::CUDA_ERROR_NOT_SUPPORTED
    );
    bad_prop.type_ = CU_MEM_ALLOCATION_TYPE_PINNED;
    bad_prop.location.type_ = CU_MEM_LOCATION_TYPE_HOST;
    assert_eq!(
        unsafe {
            cuMemGetAllocationGranularity(
                &mut min_gran,
                &bad_prop,
                CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        },
        CUresult::CUDA_ERROR_NOT_SUPPORTED
    );

    // 3. Create context & capture initial VRAM budget
    let mut ctx: CUcontext = ptr::null_mut();
    assert_eq!(
        unsafe { cuCtxCreate_v2(&mut ctx, 0, dev) },
        CUresult::CUDA_SUCCESS
    );
    let mut free_before = 0usize;
    let mut total_vram = 0usize;
    assert_eq!(
        unsafe { cuMemGetInfo_v2(&mut free_before, &mut total_vram) },
        CUresult::CUDA_SUCCESS
    );

    // 4. Reserve 8 MiB contiguous VA (4 * 2 MiB chunks)
    let gran = min_gran;
    let va_size = 4 * gran;
    let mut base_va: CUdeviceptr = 0;
    assert_eq!(
        unsafe { cuMemAddressReserve(&mut base_va, va_size, 0, 0, 0) },
        CUresult::CUDA_SUCCESS
    );
    assert_ne!(base_va, 0);
    assert_eq!(base_va % gran as u64, 0);

    // Unaligned / zero-size / bad flags rejection
    let mut bad_va: CUdeviceptr = 0;
    assert_eq!(
        unsafe { cuMemAddressReserve(&mut bad_va, gran + 4096, 0, 0, 0) },
        CUresult::CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        unsafe { cuMemAddressReserve(&mut bad_va, gran, 3, 0, 0) },
        CUresult::CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        unsafe { cuMemAddressReserve(&mut bad_va, gran, 0, base_va + 4096, 0) },
        CUresult::CUDA_ERROR_INVALID_VALUE
    );

    // 5. Create 2 physical handles (2 MiB each) -> map at chunk 0 and chunk 2 (leaving hole at chunk 1)
    let mut h0: CUmemGenericAllocationHandle = 0;
    let mut h1: CUmemGenericAllocationHandle = 0;
    assert_eq!(
        unsafe { cuMemCreate(&mut h0, gran, &prop, 0) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        unsafe { cuMemCreate(&mut h1, gran, &prop, 0) },
        CUresult::CUDA_SUCCESS
    );

    // Properties inspection
    let mut got_prop = CUmemAllocationProp {
        type_: 0,
        requestedHandleTypes: 0,
        location: CUmemLocation::default(),
        win32HandleMetaData: ptr::null_mut(),
        allocFlags: CUmemAllocationPropAllocFlags::default(),
    };
    assert_eq!(
        unsafe { cuMemGetAllocationPropertiesFromHandle(&mut got_prop, h0) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(got_prop.type_, CU_MEM_ALLOCATION_TYPE_PINNED);
    assert_eq!(got_prop.location.type_, CU_MEM_LOCATION_TYPE_DEVICE);
    assert_eq!(got_prop.location.id, dev);

    // Cannot free reserved VA while mapped; cannot map overlapping or unaligned
    assert_eq!(
        cuMemMap(base_va + 4096, gran, 0, h0, 0),
        CUresult::CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(cuMemMap(base_va, gran, 0, h0, 0), CUresult::CUDA_SUCCESS);
    // Overlapping mapping at chunk 0 MUST fail
    assert_eq!(
        cuMemMap(base_va, gran, 0, h1, 0),
        CUresult::CUDA_ERROR_INVALID_VALUE
    );
    // Map chunk 2 at +4 MiB (leaving chunk 1 as unmapped sparse hole!)
    assert_eq!(
        cuMemMap(base_va + (2 * gran) as u64, gran, 0, h1, 0),
        CUresult::CUDA_SUCCESS
    );

    // Physical aliasing: map h0 ALSO at chunk 3 (+6 MiB)!
    assert_eq!(
        cuMemMap(base_va + (3 * gran) as u64, gran, 0, h0, 0),
        CUresult::CUDA_SUCCESS
    );

    // Cannot free VA while still mapped
    assert_eq!(
        cuMemAddressFree(base_va, va_size),
        CUresult::CUDA_ERROR_INVALID_VALUE
    );

    // 6. Access permissions enforcement (PROT_NONE by default -> reject transfers until PROT_READ/READWRITE)
    let mut probe_word: u32 = 0x1234_5678;
    assert_eq!(
        unsafe { cuMemcpyHtoD_v2(base_va, (&probe_word as *const u32).cast(), 4) },
        CUresult::CUDA_ERROR_INVALID_VALUE
    );
    let mut acc_flags: u64 = 999;
    let loc = CUmemLocation {
        type_: CU_MEM_LOCATION_TYPE_DEVICE,
        id: dev,
    };
    assert_eq!(
        unsafe { cuMemGetAccess(&mut acc_flags, &loc, base_va) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(acc_flags, CU_MEM_ACCESS_FLAGS_PROT_NONE as u64);

    // Set PROT_READ on chunk 0 -> DtoH ok, HtoD rejected!
    let desc_ro = CUmemAccessDesc {
        location: loc,
        flags: CU_MEM_ACCESS_FLAGS_PROT_READ,
    };
    assert_eq!(
        unsafe { cuMemSetAccess(base_va, gran, &desc_ro, 1) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        unsafe { cuMemGetAccess(&mut acc_flags, &loc, base_va) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(acc_flags, CU_MEM_ACCESS_FLAGS_PROT_READ as u64);
    assert_eq!(
        unsafe { cuMemcpyHtoD_v2(base_va, (&probe_word as *const u32).cast(), 4) },
        CUresult::CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        unsafe { cuMemcpyDtoH_v2((&mut probe_word as *mut u32).cast(), base_va, 4) },
        CUresult::CUDA_SUCCESS
    );

    // Unmapped hole at chunk 1 MUST reject SetAccess & transfers
    let desc_rw = CUmemAccessDesc {
        location: loc,
        flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    assert_eq!(
        unsafe { cuMemSetAccess(base_va + gran as u64, gran, &desc_rw, 1) },
        CUresult::CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        unsafe { cuMemcpyHtoD_v2(base_va + gran as u64, (&probe_word as *const u32).cast(), 4,) },
        CUresult::CUDA_ERROR_INVALID_VALUE
    );

    // Set READWRITE on chunk 0, chunk 2, chunk 3
    assert_eq!(
        unsafe { cuMemSetAccess(base_va, gran, &desc_rw, 1) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        unsafe { cuMemSetAccess(base_va + (2 * gran) as u64, 2 * gran, &desc_rw, 1) },
        CUresult::CUDA_SUCCESS
    );

    // Test physical aliasing across sparse VA: write via chunk 0, read back via chunk 3!
    let alias_pattern: Vec<u32> = (0..1024).map(|i| 0xA500_0000u32 + i).collect();
    assert_eq!(
        unsafe { cuMemcpyHtoD_v2(base_va, alias_pattern.as_ptr().cast(), 4096) },
        CUresult::CUDA_SUCCESS
    );
    let mut alias_readback = vec![0u32; 1024];
    assert_eq!(
        unsafe {
            cuMemcpyDtoH_v2(
                alias_readback.as_mut_ptr().cast(),
                base_va + (3 * gran) as u64,
                4096,
            )
        },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(alias_readback, alias_pattern);

    // Unmap alias at chunk 3, release h0/h1 user refs while chunks 0 and 2 remain mapped!
    assert_eq!(
        cuMemUnmap(base_va + (3 * gran) as u64, gran),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuMemRelease(h0), CUresult::CUDA_SUCCESS);
    // Releasing twice MUST fail
    assert_eq!(cuMemRelease(h0), CUresult::CUDA_ERROR_INVALID_VALUE);

    // Retain handle from mapped VA & release again
    let mut retained: CUmemGenericAllocationHandle = 0;
    assert_eq!(
        unsafe { cuMemRetainAllocationHandle(&mut retained, (base_va + 128) as *mut c_void) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(retained, h0);
    assert_eq!(cuMemRelease(retained), CUresult::CUDA_SUCCESS);

    // Verify backing memory is STILL alive (VRAM allocated didn't drop while mapped!)
    let mut free_while_mapped = 0usize;
    assert_eq!(
        unsafe { cuMemGetInfo_v2(&mut free_while_mapped, ptr::null_mut()) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(free_before - free_while_mapped, 2 * gran);

    // 7. Fill the hole at chunk 1 with a new handle h2 (released immediately after map!) so [0..3*gran) is
    //    ONE contiguous 6 MiB sparse VA backed by 3 independent physical VkDeviceMemory chunks!
    let mut h2: CUmemGenericAllocationHandle = 0;
    assert_eq!(
        unsafe { cuMemCreate(&mut h2, gran, &prop, 0) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemMap(base_va + gran as u64, gran, 0, h2, 0),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        unsafe { cuMemSetAccess(base_va + gran as u64, gran, &desc_rw, 1) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuMemRelease(h2), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemRelease(h1), CUresult::CUDA_SUCCESS);

    // Execute REAL RX 590 GME kernel spanning across BOTH 2 MiB boundaries [0..6 MiB)!
    let total_bytes = 3 * gran;
    let total_elems = total_bytes / 4; // 1,572,864 i32 elements across 3 physical chunks!
    let host_in: Vec<i32> = (0..total_elems as i32)
        .map(|i| i.wrapping_mul(17).wrapping_sub(5000))
        .collect();
    let add_val: u32 = 42;
    let expected: Vec<i32> = host_in
        .iter()
        .map(|&v| v.wrapping_add(add_val as i32))
        .collect();

    assert_eq!(
        unsafe { cuMemcpyHtoD_v2(base_va, host_in.as_ptr().cast(), total_bytes) },
        CUresult::CUDA_SUCCESS
    );

    let mut module: CUmodule = ptr::null_mut();
    let mut func: CUfunction = ptr::null_mut();
    unsafe {
        assert_eq!(
            cuModuleLoadData(&mut module, VMM_ADD_PTX.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut func, module, c"vmm_add_const_i32".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        let mut ptr_arg = base_va;
        let mut add_arg = add_val;
        let mut n_arg = total_elems as u32;
        let mut params: [*mut c_void; 3] = [
            (&mut ptr_arg as *mut CUdeviceptr).cast(),
            (&mut add_arg as *mut u32).cast(),
            (&mut n_arg as *mut u32).cast(),
        ];
        assert_eq!(
            cuLaunchKernel(
                func,
                (total_elems / 64) as u32,
                1,
                1,
                64,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS
        );
    }
    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

    let mut host_out = vec![0i32; total_elems];
    assert_eq!(
        unsafe { cuMemcpyDtoH_v2(host_out.as_mut_ptr().cast(), base_va, total_bytes) },
        CUresult::CUDA_SUCCESS
    );
    let out_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(host_out.as_ptr().cast::<u8>(), total_bytes) };
    let exp_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(expected.as_ptr().cast::<u8>(), total_bytes) };
    let rep = compare_strict("vmm_multichunk_6mib_kernel", exp_bytes, out_bytes, 8);
    assert!(
        rep.passed && rep.different_bytes == 0,
        "VMM multi-chunk kernel STRICT mismatch: {} diff bytes",
        rep.different_bytes
    );

    // 8. Context isolation check: second context cannot access/unmap/free ctx1's VMM range
    let mut ctx2: CUcontext = ptr::null_mut();
    assert_eq!(
        unsafe { cuCtxCreate_v2(&mut ctx2, 0, dev) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemUnmap(base_va, total_bytes),
        CUresult::CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        cuMemAddressFree(base_va, va_size),
        CUresult::CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(cuCtxDestroy_v2(ctx2), CUresult::CUDA_SUCCESS);
    assert_eq!(cuCtxSetCurrent(ctx), CUresult::CUDA_SUCCESS);

    // 9. OOM enforcement (> total VRAM)
    let mut oom_handle: CUmemGenericAllocationHandle = 0;
    let huge = ((total_vram / gran) + 4) * gran;
    assert_eq!(
        unsafe { cuMemCreate(&mut oom_handle, huge, &prop, 0) },
        CUresult::CUDA_ERROR_OUT_OF_MEMORY
    );

    // 10. Multi-chunk unmap + VA free + verify 100% VRAM & module cleanup
    assert_eq!(cuMemUnmap(base_va, total_bytes), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAddressFree(base_va, va_size), CUresult::CUDA_SUCCESS);

    let mut free_after = 0usize;
    assert_eq!(
        unsafe { cuMemGetInfo_v2(&mut free_after, ptr::null_mut()) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        free_after, free_before,
        "VMM physical memory leaked after release + unmap"
    );

    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
    assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
}

const WRITE_TENSOR_PTRS_PTX: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_61\n",
    ".address_size 64\n",
    ".visible .entry write_tensor_ptrs(\n",
    "    .param .u64 p_out,\n",
    "    .param .u64 p_alloc,\n",
    "    .param .u64 p_vmm,\n",
    "    .param .u64 p_off0,\n",
    "    .param .u64 p_off1\n",
    ") {\n",
    "    .reg .u64 %rd<8>;\n",
    "    ld.param.u64 %rd0, [p_out];\n",
    "    ld.param.u64 %rd1, [p_alloc];\n",
    "    ld.param.u64 %rd2, [p_vmm];\n",
    "    ld.param.u64 %rd3, [p_off0];\n",
    "    ld.param.u64 %rd4, [p_off1];\n",
    "    cvta.to.global.u64 %rd0, %rd0;\n",
    "    add.u64 %rd5, %rd1, %rd3;\n",
    "    add.u64 %rd6, %rd2, %rd4;\n",
    "    st.global.u64 [%rd0], %rd5;\n",
    "    add.u64 %rd7, %rd0, 8;\n",
    "    st.global.u64 [%rd7], %rd6;\n",
    "    ret;\n",
    "}\n\0",
)
.as_bytes();

#[test]
fn driver_disjoint_aperture_and_gpu_written_bda_resolution_live_rx590() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut count = 0;
    assert_eq!(
        unsafe { cuDeviceGetCount(&mut count) },
        CUresult::CUDA_SUCCESS
    );
    if count == 0 {
        return;
    }
    let mut dev = -1;
    assert_eq!(unsafe { cuDeviceGet(&mut dev, 0) }, CUresult::CUDA_SUCCESS);
    let mut ctx: CUcontext = ptr::null_mut();
    assert_eq!(
        unsafe { cuCtxCreate_v2(&mut ctx, 0, dev) },
        CUresult::CUDA_SUCCESS
    );

    // 1. Verify GpuMemoryManager aperture is at >= 16 TiB (0x1000_0000_0000), completely
    //    disjoint from Mesa RADV low-48-bit BDA space (~0x0001_xxxx_xxxx) and VMM (1 TiB..16 TiB).
    let mut d_alloc: CUdeviceptr = 0;
    let mut d_ptrs: CUdeviceptr = 0;
    assert_eq!(
        unsafe { cuMemAlloc_v2(&mut d_alloc, 4096) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        unsafe { cuMemAlloc_v2(&mut d_ptrs, 64) },
        CUresult::CUDA_SUCCESS
    );
    assert!(
        d_alloc >= 0x1000_0000_0000,
        "cuMemAlloc_v2 VA {d_alloc:#x} must be >= 0x1000_0000_0000 (disjoint from RADV BDA & VMM)"
    );

    // 2. Reserve + map a 2 MiB VMM buffer (1 TiB..16 TiB).
    let prop = CUmemAllocationProp {
        type_: CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: CU_MEM_HANDLE_TYPE_NONE,
        location: CUmemLocation {
            type_: CU_MEM_LOCATION_TYPE_DEVICE,
            id: 0,
        },
        win32HandleMetaData: ptr::null_mut(),
        allocFlags: CUmemAllocationPropAllocFlags::default(),
    };
    let mut gran = 0usize;
    assert_eq!(
        unsafe {
            cuMemGetAllocationGranularity(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        },
        CUresult::CUDA_SUCCESS
    );
    let mut vmm_va: CUdeviceptr = 0;
    let mut vmm_h: CUmemGenericAllocationHandle = 0;
    assert_eq!(
        unsafe { cuMemAddressReserve(&mut vmm_va, gran, gran, 0, 0) },
        CUresult::CUDA_SUCCESS
    );
    assert!(
        (0x0100_0000_0000..0x1000_0000_0000).contains(&vmm_va),
        "VMM VA {vmm_va:#x} must lie in [0x0100_0000_0000, 0x1000_0000_0000)"
    );
    assert_eq!(
        unsafe { cuMemCreate(&mut vmm_h, gran, &prop, 0) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuMemMap(vmm_va, gran, 0, vmm_h, 0), CUresult::CUDA_SUCCESS);
    let desc_rw = CUmemAccessDesc {
        location: CUmemLocation {
            type_: CU_MEM_LOCATION_TYPE_DEVICE,
            id: 0,
        },
        flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    assert_eq!(
        unsafe { cuMemSetAccess(vmm_va, gran, &desc_rw, 1) },
        CUresult::CUDA_SUCCESS
    );

    // 3. Launch GPU kernel writing translated raw Vulkan BDAs (d_alloc+256, vmm_va+512) to d_ptrs.
    let mut m_ptr: CUmodule = ptr::null_mut();
    let mut f_ptr: CUfunction = ptr::null_mut();
    let mut m_add: CUmodule = ptr::null_mut();
    let mut f_add: CUfunction = ptr::null_mut();
    let mut off0: u64 = 256;
    let mut off1: u64 = 512;
    unsafe {
        assert_eq!(
            cuModuleLoadData(&mut m_ptr, WRITE_TENSOR_PTRS_PTX.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut f_ptr, m_ptr, c"write_tensor_ptrs".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleLoadData(&mut m_add, VMM_ADD_PTX.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut f_add, m_add, c"vmm_add_const_i32".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        let mut p_out = d_ptrs;
        let mut p_alloc = d_alloc;
        let mut p_vmm = vmm_va;
        let mut params: [*mut c_void; 5] = [
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut p_alloc as *mut CUdeviceptr).cast(),
            (&mut p_vmm as *mut CUdeviceptr).cast(),
            (&mut off0 as *mut u64).cast(),
            (&mut off1 as *mut u64).cast(),
        ];
        assert_eq!(
            cuLaunchKernel(
                f_ptr,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS
        );
    }
    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

    let mut raw_bdas = [0u64; 2];
    assert_eq!(
        unsafe { cuMemcpyDtoH_v2(raw_bdas.as_mut_ptr().cast(), d_ptrs, 16) },
        CUresult::CUDA_SUCCESS
    );
    assert_ne!(raw_bdas[0], 0);
    assert_ne!(raw_bdas[1], 0);
    assert!(
        raw_bdas[0] < 0x0100_0000_0000 && raw_bdas[1] < 0x0100_0000_0000,
        "GPU-written Vulkan BDAs ({:#x}, {:#x}) must be disjoint from synthetic VMM/GpuMemoryManager apertures",
        raw_bdas[0],
        raw_bdas[1]
    );

    // 4. Verify cuMemGetAddressRange_v2 resolves BOTH synthetic VAs AND raw Vulkan BDAs.
    for &(addr, expect_base, expect_min_size) in &[
        (d_alloc + 256, d_alloc, 4096usize),
        (vmm_va + 512, vmm_va, gran),
        (raw_bdas[0], raw_bdas[0] - 256, 4096usize),
        (raw_bdas[1], raw_bdas[1] - 512, gran),
    ] {
        let mut base = 0u64;
        let mut sz = 0usize;
        assert_eq!(
            unsafe { cuMemGetAddressRange_v2(&mut base, &mut sz, addr) },
            CUresult::CUDA_SUCCESS,
            "cuMemGetAddressRange_v2 failed for {addr:#x}"
        );
        assert_eq!(base, expect_base);
        assert!(sz >= expect_min_size);
    }

    // 5. Verify cuMemcpyHtoD/DtoH AND cuLaunchKernel work directly on raw Vulkan BDAs (both alloc & VMM)!
    let init_vals: Vec<i32> = (0..64i32).map(|i| i * 3 + 10).collect();
    let expected: Vec<i32> = init_vals.iter().map(|&v| v + 7).collect();
    for &bda in &raw_bdas {
        assert_eq!(
            unsafe { cuMemcpyHtoD_v2(bda, init_vals.as_ptr().cast(), 256) },
            CUresult::CUDA_SUCCESS
        );
        let mut ptr_arg = bda;
        let mut add_arg: u32 = 7;
        let mut n_arg: u32 = 64;
        let mut params: [*mut c_void; 3] = [
            (&mut ptr_arg as *mut CUdeviceptr).cast(),
            (&mut add_arg as *mut u32).cast(),
            (&mut n_arg as *mut u32).cast(),
        ];
        assert_eq!(
            unsafe {
                cuLaunchKernel(
                    f_add,
                    1,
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
        let mut out_vals = vec![0i32; 64];
        assert_eq!(
            unsafe { cuMemcpyDtoH_v2(out_vals.as_mut_ptr().cast(), bda, 256) },
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(out_vals, expected, "raw BDA kernel mismatch for {bda:#x}");
    }

    assert_eq!(cuModuleUnload(m_add), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(m_ptr), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemUnmap(vmm_va, gran), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemRelease(vmm_h), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAddressFree(vmm_va, gran), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_ptrs), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_alloc), CUresult::CUDA_SUCCESS);
    assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
}

const FUSION_80B_STRUCT_PTX: &[u8] = concat!(
    ".version 7.8\n",
    ".target sm_61\n",
    ".address_size 64\n",
    ".visible .entry fusion_80b_add(\n",
    "    .param .u64 p_out,\n",
    "    .param .align 8 .b8 p_fusion[80]\n",
    ") {\n",
    "    .reg .pred %p<3>;\n",
    "    .reg .u32 %r<5>;\n",
    "    .reg .u64 %rd<9>;\n",
    "    ld.param.u64 %rd0, [p_out];\n",
    "    ld.param.u64 %rd1, [p_fusion+0];\n",
    "    ld.param.u64 %rd2, [p_fusion+8];\n",
    "    ld.param.u64 %rd3, [p_fusion+16];\n",
    "    ld.param.u32 %r0, [p_fusion+24];\n",
    "    mov.u32 %r1, %tid.x;\n",
    "    setp.ge.u32 %p0, %r1, %r0;\n",
    "    @%p0 bra L_END;\n",
    "    cvt.u64.u32 %rd4, %r1;\n",
    "    shl.b64 %rd4, %rd4, 2;\n",
    "    add.u64 %rd5, %rd1, %rd4;\n",
    "    ld.global.u32 %r2, [%rd5];\n",
    "    add.u64 %rd6, %rd2, %rd4;\n",
    "    ld.global.u32 %r3, [%rd6];\n",
    "    add.u32 %r2, %r2, %r3;\n",
    "    setp.eq.u64 %p1, %rd3, 0;\n",
    "    @%p1 bra L_STORE;\n",
    "    add.u64 %rd7, %rd3, %rd4;\n",
    "    ld.global.u32 %r4, [%rd7];\n",
    "    add.u32 %r2, %r2, %r4;\n",
    "L_STORE:\n",
    "    add.u64 %rd8, %rd0, %rd4;\n",
    "    st.global.u32 [%rd8], %r2;\n",
    "L_END:\n",
    "    ret;\n",
    "}\n\0",
)
.as_bytes();

#[test]
fn driver_by_value_80b_struct_param_ptr_translation_live_rx590() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut count = 0;
    assert_eq!(
        unsafe { cuDeviceGetCount(&mut count) },
        CUresult::CUDA_SUCCESS
    );
    if count == 0 {
        return;
    }
    let mut dev = -1;
    assert_eq!(unsafe { cuDeviceGet(&mut dev, 0) }, CUresult::CUDA_SUCCESS);
    let mut ctx: CUcontext = ptr::null_mut();
    assert_eq!(
        unsafe { cuCtxCreate_v2(&mut ctx, 0, dev) },
        CUresult::CUDA_SUCCESS
    );

    let n = 64usize;
    let bytes = n * 4;
    let mut d_a: CUdeviceptr = 0;
    let mut d_out: CUdeviceptr = 0;
    assert_eq!(
        unsafe { cuMemAlloc_v2(&mut d_a, bytes) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        unsafe { cuMemAlloc_v2(&mut d_out, bytes) },
        CUresult::CUDA_SUCCESS
    );

    // Put second operand inside a VMM-mapped 2 MiB region (mirrors ggml-cuda fusion args).
    let prop = CUmemAllocationProp {
        type_: CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: CU_MEM_HANDLE_TYPE_NONE,
        location: CUmemLocation {
            type_: CU_MEM_LOCATION_TYPE_DEVICE,
            id: 0,
        },
        win32HandleMetaData: ptr::null_mut(),
        allocFlags: CUmemAllocationPropAllocFlags::default(),
    };
    let mut gran = 0usize;
    assert_eq!(
        unsafe {
            cuMemGetAllocationGranularity(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        },
        CUresult::CUDA_SUCCESS
    );
    let mut vmm_b: CUdeviceptr = 0;
    let mut vmm_h: CUmemGenericAllocationHandle = 0;
    assert_eq!(
        unsafe { cuMemAddressReserve(&mut vmm_b, gran, gran, 0, 0) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        unsafe { cuMemCreate(&mut vmm_h, gran, &prop, 0) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuMemMap(vmm_b, gran, 0, vmm_h, 0), CUresult::CUDA_SUCCESS);
    let desc_rw = CUmemAccessDesc {
        location: CUmemLocation {
            type_: CU_MEM_LOCATION_TYPE_DEVICE,
            id: 0,
        },
        flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    assert_eq!(
        unsafe { cuMemSetAccess(vmm_b, gran, &desc_rw, 1) },
        CUresult::CUDA_SUCCESS
    );

    let host_a: Vec<u32> = (0..n as u32).map(|i| i * 11 + 3).collect();
    let host_b: Vec<u32> = (0..n as u32).map(|i| i * 7 + 100).collect();
    let expected: Vec<u32> = host_a.iter().zip(&host_b).map(|(&a, &b)| a + b).collect();
    assert_eq!(
        unsafe { cuMemcpyHtoD_v2(d_a, host_a.as_ptr().cast(), bytes) },
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        unsafe { cuMemcpyHtoD_v2(vmm_b + 1024, host_b.as_ptr().cast(), bytes) },
        CUresult::CUDA_SUCCESS
    );

    let mut module: CUmodule = ptr::null_mut();
    let mut func: CUfunction = ptr::null_mut();
    unsafe {
        assert_eq!(
            cuModuleLoadData(&mut module, FUSION_80B_STRUCT_PTX.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut func, module, c"fusion_80b_add".as_ptr()),
            CUresult::CUDA_SUCCESS
        );

        // Verify cuFuncGetParamInfo reports exact 80-byte size (critical for CUDA Graph capture!).
        let mut p_off = 0usize;
        let mut p_sz = 0usize;
        assert_eq!(
            cuFuncGetParamInfo(func, 1, &mut p_off, &mut p_sz),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(p_off, 8);
        assert_eq!(p_sz, 80);

        // Build 80-byte struct with:
        // +0: cuMemAlloc_v2 ptr, +8: VMM ptr (+1024 offset), +16: NULL (0),
        // +24: n (u32), +72: uninitialized host stack tail (0x7f51_0000_0000).
        let mut fusion_struct = [0u8; 80];
        fusion_struct[0..8].copy_from_slice(&d_a.to_le_bytes());
        fusion_struct[8..16].copy_from_slice(&(vmm_b + 1024).to_le_bytes());
        fusion_struct[16..24].copy_from_slice(&0u64.to_le_bytes());
        fusion_struct[24..28].copy_from_slice(&(n as u32).to_le_bytes());
        fusion_struct[72..80].copy_from_slice(&0x7f51_0000_0000u64.to_le_bytes());

        let mut p_out = d_out;
        let mut params: [*mut c_void; 2] = [
            (&mut p_out as *mut CUdeviceptr).cast(),
            fusion_struct.as_mut_ptr().cast(),
        ];
        assert_eq!(
            cuLaunchKernel(
                func,
                1,
                1,
                1,
                64,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS
        );
    }
    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

    let mut gpu_out = vec![0u32; n];
    assert_eq!(
        unsafe { cuMemcpyDtoH_v2(gpu_out.as_mut_ptr().cast(), d_out, bytes) },
        CUresult::CUDA_SUCCESS
    );
    let exp_bytes = unsafe { std::slice::from_raw_parts(expected.as_ptr().cast::<u8>(), bytes) };
    let out_bytes = unsafe { std::slice::from_raw_parts(gpu_out.as_ptr().cast::<u8>(), bytes) };
    let rep = compare_strict("by_value_80b_struct_param", exp_bytes, out_bytes, 8);
    assert!(
        rep.passed && rep.different_bytes == 0,
        "80B struct param kernel mismatch: {} diff bytes",
        rep.different_bytes
    );

    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemUnmap(vmm_b, gran), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemRelease(vmm_h), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAddressFree(vmm_b, gran), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
    assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
}
