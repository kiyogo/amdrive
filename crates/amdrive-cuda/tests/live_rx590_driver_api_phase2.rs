//! Phase II CUDA Driver API live RX 590 GME test suite:
//! - `cuGetProcAddress` / `cuGetProcAddress_v2` (real symbol dispatch + honest NOT_FOUND)
//! - Per-thread context push/pop stack, `cuCtxGetDevice`, `cuCtxGetApiVersion`
//! - Multi-threaded concurrent context/kernel execution safety
//! - Primary context state/flags/reset (`cuDevicePrimaryCtxGetState/SetFlags/Reset`)
//! - Pinned host memory (`cuMemHostAlloc`, `cuMemHostGetDevicePointer_v2` zero-copy GPU write)
//! - Async transfers/memsets (`cuMemcpy*Async_v2`, `cuMemsetD32Async`) + invalid stream rejection
//! - Real `gfx803` code-object function attributes (`cuFuncGetAttribute`) & occupancy

use amdrive_cuda::abi::*;
use amdrive_cuda::*;
use std::ffi::c_void;
use std::ptr;

const DOUBLE_I32_PTX: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_61\n",
    ".address_size 64\n",
    ".visible .entry double_i32(\n",
    "    .param .u64 p_buf,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<6>;\n",
    "    .reg .u64 %rd<4>;\n",
    "    ld.param.u64 %rd1, [p_buf];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r2, %r1;\n",
    "    @%p1 bra L_END;\n",
    "    cvta.to.global.u64 %rd2, %rd1;\n",
    "    mul.wide.u32 %rd3, %r2, 4;\n",
    "    add.u64 %rd2, %rd2, %rd3;\n",
    "    ld.global.u32 %r5, [%rd2];\n",
    "    add.s32 %r5, %r5, %r5;\n",
    "    st.global.u32 [%rd2], %r5;\n",
    "L_END:\n",
    "    ret;\n",
    "}\n\0"
)
.as_bytes();

#[test]
fn driver_api_phase2_proc_addr_stack_pinned_async_and_multithread() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut dev_count = 0;
    assert_eq!(
        unsafe { cuDeviceGetCount(&mut dev_count) },
        CUresult::CUDA_SUCCESS
    );
    if dev_count == 0 {
        return;
    }

    // 1. cuGetProcAddress / cuGetProcAddress_v2
    unsafe {
        let mut pfn: *mut c_void = ptr::null_mut();
        let mut status: i32 = -1;
        assert_eq!(
            cuGetProcAddress_v2(
                c"cuDriverGetVersion".as_ptr(),
                &mut pfn,
                11000,
                0,
                &mut status
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(status, CU_GET_PROC_ADDRESS_SUCCESS);
        assert!(!pfn.is_null());
        // Invoke resolved function pointer directly!
        let driver_ver_fn: unsafe extern "C" fn(*mut i32) -> CUresult = std::mem::transmute(pfn);
        let mut ver = 0;
        assert_eq!(driver_ver_fn(&mut ver), CUresult::CUDA_SUCCESS);
        assert_eq!(ver, AMDRIVE_REPORTED_CUDA_DRIVER_VERSION);

        // Unimplemented symbol MUST return CUDA_ERROR_NOT_FOUND & SYMBOL_NOT_FOUND
        let mut missing_fn: *mut c_void = ptr::dangling_mut::<c_void>();
        let mut missing_status: i32 = -1;
        assert_eq!(
            cuGetProcAddress_v2(
                c"cuGraphInstantiateWithParams".as_ptr(),
                &mut missing_fn,
                11000,
                0,
                &mut missing_status
            ),
            CUresult::CUDA_ERROR_NOT_FOUND
        );
        assert_eq!(missing_status, CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);
        assert!(missing_fn.is_null());
    }

    // 2. Device compute capability & primary context state/flags
    let mut dev = -1;
    let mut maj = 0;
    let mut min = 0;
    unsafe {
        assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuDeviceComputeCapability(&mut maj, &mut min, dev),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!((maj, min), (6, 1));

        assert_eq!(
            cuDevicePrimaryCtxSetFlags_v2(dev, 0x2),
            CUresult::CUDA_SUCCESS
        );
        let mut pctx: CUcontext = ptr::null_mut();
        assert_eq!(
            cuDevicePrimaryCtxRetain(&mut pctx, dev),
            CUresult::CUDA_SUCCESS
        );
        let mut flags = 0;
        let mut active = 0;
        assert_eq!(
            cuDevicePrimaryCtxGetState(dev, &mut flags, &mut active),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(flags, 0x2);
        assert_eq!(active, 1);

        // 3. Per-thread context push/pop stack
        let mut ctx2: CUcontext = ptr::null_mut();
        assert_eq!(cuCtxCreate_v2(&mut ctx2, 0, dev), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxPushCurrent_v2(pctx), CUresult::CUDA_SUCCESS);
        let mut cur: CUcontext = ptr::null_mut();
        assert_eq!(cuCtxGetCurrent(&mut cur), CUresult::CUDA_SUCCESS);
        assert_eq!(cur, pctx);

        let mut cur_dev = -1;
        assert_eq!(cuCtxGetDevice(&mut cur_dev), CUresult::CUDA_SUCCESS);
        assert_eq!(cur_dev, dev);

        let mut api_ver = 0u32;
        assert_eq!(
            cuCtxGetApiVersion(pctx, &mut api_ver),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(api_ver, 3020);

        // Pop pctx -> top restores to ctx2!
        let mut popped: CUcontext = ptr::null_mut();
        assert_eq!(cuCtxPopCurrent_v2(&mut popped), CUresult::CUDA_SUCCESS);
        assert_eq!(popped, pctx);
        assert_eq!(cuCtxGetCurrent(&mut cur), CUresult::CUDA_SUCCESS);
        assert_eq!(cur, ctx2);

        // 4. Function attributes & occupancy derived from compiled gfx803 code object
        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut module, DOUBLE_I32_PTX.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut func, module, c"double_i32".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        let mut max_threads = 0;
        let mut num_regs = 0;
        let mut local_bytes = -1;
        assert_eq!(
            cuFuncGetAttribute(
                &mut max_threads,
                CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                func
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuFuncGetAttribute(&mut num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuFuncGetAttribute(&mut local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(max_threads, 1024);
        assert!(
            num_regs >= 4,
            "expected real gfx803 VGPR count, got {num_regs}"
        );
        assert_eq!(local_bytes, 0);

        let mut active_blocks = 0;
        assert_eq!(
            cuOccupancyMaxActiveBlocksPerMultiprocessor(&mut active_blocks, func, 64, 0),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(active_blocks, 40);

        // 5. Pinned host memory zero-copy GPU kernel execution + async stream/event sync!
        let n = 1024usize;
        let bytes = n * 4;
        let mut host_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            cuMemHostAlloc(&mut host_ptr, bytes, CU_MEMHOSTALLOC_DEVICEMAP),
            CUresult::CUDA_SUCCESS
        );
        assert!(!host_ptr.is_null());
        let host_slice = std::slice::from_raw_parts_mut(host_ptr.cast::<i32>(), n);
        for (i, slot) in host_slice.iter_mut().enumerate() {
            *slot = (i as i32) - 500;
        }
        let mut mapped_dptr: CUdeviceptr = 0;
        assert_eq!(
            cuMemHostGetDevicePointer_v2(&mut mapped_dptr, host_ptr, 0),
            CUresult::CUDA_SUCCESS
        );

        let mut stream: CUstream = ptr::null_mut();
        let mut ev: CUevent = ptr::null_mut();
        assert_eq!(
            cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuEventCreate(&mut ev, 0), CUresult::CUDA_SUCCESS);

        // Execute kernel directly on pinned host-mapped GPU VA!
        let mut n_u32 = n as u32;
        let mut params: [*mut c_void; 2] = [
            (&mut mapped_dptr as *mut CUdeviceptr).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        assert_eq!(
            cuLaunchKernel(
                func,
                (n / 64) as u32,
                1,
                1,
                64,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut()
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuEventRecord(ev, stream), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuStreamWaitEvent(ptr::null_mut(), ev, 0),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuEventQuery(ev), CUresult::CUDA_SUCCESS);

        // Verify zero-copy GPU mutation directly in pinned host memory!
        for (i, &got) in host_slice.iter().enumerate() {
            assert_eq!(got, ((i as i32) - 500) * 2, "zero-copy mismatch at {i}");
        }

        // Async memcpy + memset + invalid stream rejection
        let mut d_tmp: CUdeviceptr = 0;
        assert_eq!(cuMemAlloc_v2(&mut d_tmp, bytes), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuMemsetD32Async(d_tmp, 0x1122_3344, n, stream),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuMemcpyDtoDAsync_v2(d_tmp, mapped_dptr, bytes, stream),
            CUresult::CUDA_SUCCESS
        );
        let mut readback = vec![0i32; n];
        assert_eq!(
            cuMemcpyDtoHAsync_v2(readback.as_mut_ptr().cast(), d_tmp, bytes, stream),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(readback, host_slice);

        // Bogus stream handle MUST fail cleanly!
        let bogus_stream = 0xDEAD_BEEFu64 as CUstream;
        assert_eq!(
            cuMemcpyDtoHAsync_v2(readback.as_mut_ptr().cast(), d_tmp, bytes, bogus_stream),
            CUresult::CUDA_ERROR_INVALID_HANDLE
        );

        assert_eq!(cuMemFree_v2(d_tmp), CUresult::CUDA_SUCCESS);
        assert_eq!(cuEventDestroy_v2(ev), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamDestroy_v2(stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFreeHost(host_ptr), CUresult::CUDA_SUCCESS);
        assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);

        // 6. Multi-thread safety: two worker threads bind pctx independently and allocate/compute!
        let pctx_raw = pctx as usize;
        let handles: Vec<_> = (0..2)
            .map(|tid| {
                std::thread::spawn(move || {
                    let mut c: CUcontext = ptr::null_mut();
                    // Fresh thread has no current context yet!
                    assert_eq!(cuCtxGetCurrent(&mut c), CUresult::CUDA_SUCCESS);
                    assert!(c.is_null());
                    assert_eq!(
                        cuCtxSetCurrent(pctx_raw as CUcontext),
                        CUresult::CUDA_SUCCESS
                    );
                    let mut d: CUdeviceptr = 0;
                    assert_eq!(cuMemAlloc_v2(&mut d, 256), CUresult::CUDA_SUCCESS);
                    let pat = 0xAA00_0000u32 | (tid as u32);
                    assert_eq!(cuMemsetD32_v2(d, pat, 64), CUresult::CUDA_SUCCESS);
                    let mut got = [0u32; 64];
                    assert_eq!(
                        cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d, 256),
                        CUresult::CUDA_SUCCESS
                    );
                    assert!(got.iter().all(|&v| v == pat));
                    assert_eq!(cuMemFree_v2(d), CUresult::CUDA_SUCCESS);
                })
            })
            .collect();
        for h in handles {
            h.join().expect("worker thread panicked");
        }

        assert_eq!(cuCtxDestroy_v2(ctx2), CUresult::CUDA_SUCCESS);
        assert_eq!(cuDevicePrimaryCtxReset_v2(dev), CUresult::CUDA_SUCCESS);
        let mut active_after = 1;
        assert_eq!(
            cuDevicePrimaryCtxGetState(dev, &mut flags, &mut active_after),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(active_after, 0);
    }
}
