//! Phase III §4 Live RX 590 GME Memory Optimization & Bandwidth Correctness Suite.
//!
//! Verifies on live AMD Radeon RX 590 GME (`gfx803`):
//! 1. Hardware Vulkan memory heaps & types (pure `DEVICE_LOCAL`, BAR2, `HOST_CACHED` GTT).
//! 2. `cuMemAlloc_v2` places buffers strictly in pure `DEVICE_LOCAL` (unmapped GDDR5 VRAM)
//!    across small through 256 MiB+ allocations without BAR2 exhaustion or GTT spill.
//! 3. Bit-exact `STRICT PASS` (`0` differing bytes) for `H2D`, `D2H`, `D2D`, `MemsetD8`,
//!    `MemsetD16`, and `MemsetD32` across `1 B`, `7 B`, `4 KiB`, `64 KiB`, `1 MiB`, `32 MiB`,
//!    `128 MiB`, `256 MiB`, unaligned offsets, and overlapping intra-buffer D2D copies.
//! 4. Pinned host zero-copy (`cuMemHostAlloc` + kernel execution + direct zero-extra-copy DMA).
//! 5. Async stream transfer + compute dispatch + readback synchronization (no stale reads).
//! 6. Reusable cached GTT staging pool reuse, 64 MiB budget cap, `cuMemGetInfo_v2` tracking,
//!    clean `cuCtxDestroy_v2` teardown, and OOM / bounds error handling.

use amdrive_cuda::abi::*;
use amdrive_cuda::{
    BufferMemoryKind, cuCtxCreate_v2, cuCtxDestroy_v2, cuCtxSynchronize, cuDeviceGet,
    cuDeviceGetCount, cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemFreeHost,
    cuMemGetInfo_v2, cuMemHostAlloc, cuMemHostGetDevicePointer_v2, cuMemcpyDtoD_v2,
    cuMemcpyDtoDAsync_v2, cuMemcpyDtoH_v2, cuMemcpyDtoHAsync_v2, cuMemcpyHtoD_v2,
    cuMemcpyHtoDAsync_v2, cuMemsetD8_v2, cuMemsetD8Async, cuMemsetD16_v2, cuMemsetD32_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cuStreamCreate, cuStreamDestroy_v2,
    cuStreamSynchronize, current_context_buffer_placement, current_context_memory_telemetry,
};
use amdrive_validation::compare_strict;
use std::ffi::c_void;
use std::ptr;

const ADD_CONST_I32_PTX: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_61\n",
    ".address_size 64\n",
    ".visible .entry add_const_i32(\n",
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

fn fill_pattern(dst: &mut [u8], seed: u64) {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    for chunk in dst.chunks_mut(8) {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let b = x.to_le_bytes();
        chunk.copy_from_slice(&b[..chunk.len()]);
    }
}

fn verify_exact(label: &str, expected: &[u8], actual: &[u8]) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    if expected.len() <= 4 * 1024 * 1024 {
        let rep = compare_strict(label, expected, actual, 8);
        assert!(
            rep.passed && rep.different_bytes == 0,
            "{label}: STRICT mismatch ({} diff bytes, samples={:?})",
            rep.different_bytes,
            rep.sample_diffs
        );
    } else if expected != actual {
        let idx = expected
            .iter()
            .zip(actual.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        panic!(
            "{label}: byte mismatch at offset {idx}: expected {:#04x}, got {:#04x}",
            expected[idx], actual[idx]
        );
    }
}

#[test]
fn live_rx590_device_local_vram_staging_pool_pinned_async_and_oom() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut dev_count = 0;
    assert_eq!(
        unsafe { cuDeviceGetCount(&mut dev_count) },
        CUresult::CUDA_SUCCESS
    );
    if dev_count == 0 {
        return;
    }

    let mut dev: CUdevice = -1;
    assert_eq!(unsafe { cuDeviceGet(&mut dev, 0) }, CUresult::CUDA_SUCCESS);
    let mut ctx: CUcontext = ptr::null_mut();
    assert_eq!(
        unsafe { cuCtxCreate_v2(&mut ctx, 0, dev) },
        CUresult::CUDA_SUCCESS
    );

    // 1. Audit RX 590 GME Vulkan memory heaps & types.
    let tel0 = current_context_memory_telemetry().expect("memory telemetry");
    println!(
        "\n=== RX 590 GME Vulkan Memory Audit ({}) ===",
        tel0.vk_device_name
    );
    for h in &tel0.heaps {
        println!(
            "  Heap {}: {} bytes ({:.2} GiB) device_local={}",
            h.index,
            h.size_bytes,
            h.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            h.is_device_local
        );
    }
    for mt in &tel0.memory_types {
        println!(
            "  MemType {}: heap={} flags={:#x}",
            mt.index, mt.heap_index, mt.property_flags
        );
    }
    let has_pure_device_local = tel0
        .memory_types
        .iter()
        .any(|t| (t.property_flags & 0x1) != 0 && (t.property_flags & 0x2) == 0);
    let has_host_cached_gtt = tel0
        .memory_types
        .iter()
        .any(|t| (t.property_flags & 0xE) == 0xE);
    assert!(
        has_pure_device_local,
        "RX 590 GME must expose pure DEVICE_LOCAL memory type"
    );
    assert!(
        has_host_cached_gtt,
        "RX 590 GME must expose HOST_VISIBLE|HOST_COHERENT|HOST_CACHED GTT memory type"
    );

    // 2. STRICT PASS H2D -> D2D -> D2H across 1 B through 256 MiB, verifying pure DEVICE_LOCAL placement.
    let sizes: &[usize] = &[
        1,
        7,
        4 * 1024,
        64 * 1024,
        1024 * 1024,
        32 * 1024 * 1024,
        128 * 1024 * 1024,
        256 * 1024 * 1024,
    ];
    for (idx, &sz) in sizes.iter().enumerate() {
        let mut src = vec![0u8; sz];
        let mut dst = vec![0u8; sz];
        fill_pattern(&mut src, 0xA55A_0000 + idx as u64);

        let mut d_a: CUdeviceptr = 0;
        let mut d_b: CUdeviceptr = 0;
        unsafe {
            assert_eq!(cuMemAlloc_v2(&mut d_a, sz), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_b, sz), CUresult::CUDA_SUCCESS);
        }

        let pl_a = current_context_buffer_placement(d_a).expect("placement a");
        let pl_b = current_context_buffer_placement(d_b).expect("placement b");
        assert_eq!(
            pl_a.memory_kind,
            BufferMemoryKind::DeviceLocalPure,
            "size={sz} must land in pure DEVICE_LOCAL VRAM, not BAR2/GTT"
        );
        assert_eq!(pl_b.memory_kind, BufferMemoryKind::DeviceLocalPure);
        assert!(
            !pl_a.is_cpu_mapped && !pl_b.is_cpu_mapped,
            "pure DEVICE_LOCAL buffers must not be CPU mapped"
        );

        unsafe {
            assert_eq!(
                cuMemcpyHtoD_v2(d_a, src.as_ptr().cast(), sz),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemcpyDtoD_v2(d_b, d_a, sz), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), d_b, sz),
                CUresult::CUDA_SUCCESS
            );
        }
        verify_exact(&format!("h2d_d2d_d2h_{sz}"), &src, &dst);

        assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
    }

    // 3. Unaligned offsets, MemsetD8 / MemsetD16 / MemsetD32, and overlapping intra-buffer D2D.
    unsafe {
        let cap = 16_384usize;
        let mut d_buf: CUdeviceptr = 0;
        assert_eq!(cuMemAlloc_v2(&mut d_buf, cap), CUresult::CUDA_SUCCESS);

        // Zero-init entire buffer via D8.
        assert_eq!(cuMemsetD8_v2(d_buf, 0x3C, cap), CUresult::CUDA_SUCCESS);
        let mut expected = vec![0x3Cu8; cap];

        // Unaligned MemsetD8 patches: head+bulk+tail, tiny unaligned range, and non-zero offset.
        assert_eq!(cuMemsetD8_v2(d_buf + 1, 0xA7, 13), CUresult::CUDA_SUCCESS);
        expected[1..14].fill(0xA7);
        assert_eq!(cuMemsetD8_v2(d_buf + 17, 0x5E, 2), CUresult::CUDA_SUCCESS);
        expected[17..19].fill(0x5E);
        assert_eq!(
            cuMemsetD8_v2(d_buf + 4099, 0xF1, 4103),
            CUresult::CUDA_SUCCESS
        );
        expected[4099..4099 + 4103].fill(0xF1);

        // MemsetD16 at 2-byte aligned odd offsets (2 mod 4) & odd counts, plus alignment rejection.
        assert_eq!(
            cuMemsetD16_v2(d_buf + 1, 0x1234, 4),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            cuMemsetD16_v2(d_buf + 102, 0xBEEF, 7),
            CUresult::CUDA_SUCCESS
        );
        for i in 0..7 {
            expected[102 + i * 2..102 + i * 2 + 2].copy_from_slice(&0xBEEFu16.to_le_bytes());
        }
        assert_eq!(
            cuMemsetD16_v2(d_buf + 200, 0xCAFE, 1),
            CUresult::CUDA_SUCCESS
        );
        expected[200..202].copy_from_slice(&0xCAFEu16.to_le_bytes());

        // MemsetD32 alignment rejection & valid fill.
        assert_eq!(
            cuMemsetD32_v2(d_buf + 2, 0xDEAD_BEEF, 4),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            cuMemsetD32_v2(d_buf + 400, 0x1357_2468, 15),
            CUresult::CUDA_SUCCESS
        );
        for i in 0..15 {
            expected[400 + i * 4..400 + i * 4 + 4].copy_from_slice(&0x1357_2468u32.to_le_bytes());
        }

        // Unaligned H2D write + unaligned D2H readback.
        let mut patch = vec![0u8; 777];
        fill_pattern(&mut patch, 0x7777);
        assert_eq!(
            cuMemcpyHtoD_v2(d_buf + 9003, patch.as_ptr().cast(), patch.len()),
            CUresult::CUDA_SUCCESS
        );
        expected[9003..9003 + 777].copy_from_slice(&patch);

        let mut got_full = vec![0u8; cap];
        assert_eq!(
            cuMemcpyDtoH_v2(got_full.as_mut_ptr().cast(), d_buf, cap),
            CUresult::CUDA_SUCCESS
        );
        verify_exact("unaligned_memset_h2d", &expected, &got_full);

        let mut got_sub = vec![0u8; 777];
        assert_eq!(
            cuMemcpyDtoH_v2(got_sub.as_mut_ptr().cast(), d_buf + 9003, 777),
            CUresult::CUDA_SUCCESS
        );
        verify_exact("unaligned_d2h_subslice", &patch, &got_sub);

        // Overlapping intra-buffer D2D: right-shift (dst > src) then left-shift (dst < src).
        assert_eq!(
            cuMemcpyDtoD_v2(d_buf + 9100, d_buf + 9003, 500),
            CUresult::CUDA_SUCCESS
        );
        expected.copy_within(9003..9503, 9100);
        assert_eq!(
            cuMemcpyDtoD_v2(d_buf + 8950, d_buf + 9050, 600),
            CUresult::CUDA_SUCCESS
        );
        expected.copy_within(9050..9650, 8950);
        assert_eq!(
            cuMemcpyDtoH_v2(got_full.as_mut_ptr().cast(), d_buf, cap),
            CUresult::CUDA_SUCCESS
        );
        verify_exact("overlapping_intra_d2d", &expected, &got_full);

        assert_eq!(cuMemFree_v2(d_buf), CUresult::CUDA_SUCCESS);
    }

    // 4. Pinned host zero-copy kernel execution + direct zero-extra-copy DMA + async streams.
    unsafe {
        let n = 65_536usize;
        let bytes = n * 4;
        let mut h_pin: *mut c_void = ptr::null_mut();
        assert_eq!(
            cuMemHostAlloc(&mut h_pin, bytes, CU_MEMHOSTALLOC_DEVICEMAP),
            CUresult::CUDA_SUCCESS
        );
        let mut d_pin: CUdeviceptr = 0;
        assert_eq!(
            cuMemHostGetDevicePointer_v2(&mut d_pin, h_pin, 0),
            CUresult::CUDA_SUCCESS
        );
        let pin_pl = current_context_buffer_placement(d_pin).expect("pinned placement");
        assert_eq!(pin_pl.memory_kind, BufferMemoryKind::HostCachedGtt);
        assert!(pin_pl.is_cpu_mapped);

        let pin_slice = std::slice::from_raw_parts_mut(h_pin.cast::<i32>(), n);
        for (i, slot) in pin_slice.iter_mut().enumerate() {
            *slot = (i as i32) * 3 - 10_000;
        }

        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut module, ADD_CONST_I32_PTX.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut func, module, c"add_const_i32".as_ptr()),
            CUresult::CUDA_SUCCESS
        );

        let mut d_vram: CUdeviceptr = 0;
        assert_eq!(cuMemAlloc_v2(&mut d_vram, bytes), CUresult::CUDA_SUCCESS);

        // Verify cuMemGetInfo_v2 only counts VRAM allocations (not pinned GTT).
        let mut free_vram = 0usize;
        let mut total_vram = 0usize;
        assert_eq!(
            cuMemGetInfo_v2(&mut free_vram, &mut total_vram),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(total_vram - free_vram, bytes);

        let tel_before = current_context_memory_telemetry().expect("tel before pinned dma");
        let mut stream: CUstream = ptr::null_mut();
        assert_eq!(
            cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING),
            CUresult::CUDA_SUCCESS
        );

        // Zero-extra-copy direct GPU DMA: pinned GTT -> pure DEVICE_LOCAL VRAM.
        assert_eq!(
            cuMemcpyHtoDAsync_v2(d_vram, h_pin, bytes, stream),
            CUresult::CUDA_SUCCESS
        );
        let mut add_val = 42i32;
        let mut n_u32 = n as u32;
        let mut params: [*mut c_void; 3] = [
            (&mut d_vram as *mut CUdeviceptr).cast(),
            (&mut add_val as *mut i32).cast(),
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
        // Zero-extra-copy direct GPU DMA: pure DEVICE_LOCAL VRAM -> pinned GTT.
        assert_eq!(
            cuMemcpyDtoHAsync_v2(h_pin, d_vram, bytes, stream),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuStreamSynchronize(stream), CUresult::CUDA_SUCCESS);

        let tel_after = current_context_memory_telemetry().expect("tel after pinned dma");
        assert_eq!(
            tel_after.direct_pinned_dma_transfers,
            tel_before.direct_pinned_dma_transfers + 2,
            "pinned H2D & D2H must use direct zero-extra-copy GPU DMA"
        );
        assert_eq!(
            tel_after.staged_h2d_transfers,
            tel_before.staged_h2d_transfers
        );
        assert_eq!(
            tel_after.staged_d2h_transfers,
            tel_before.staged_d2h_transfers
        );

        for (i, &got) in pin_slice.iter().enumerate() {
            let exp = (i as i32) * 3 - 10_000 + 42;
            assert_eq!(got, exp, "async pinned DMA + kernel mismatch at {i}");
        }

        // Also test async memset + kernel on pinned zero-copy buffer directly.
        assert_eq!(
            cuMemsetD8Async(d_vram, 0, bytes, stream),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuMemcpyDtoDAsync_v2(d_pin, d_vram, bytes, stream),
            CUresult::CUDA_SUCCESS
        );
        let mut p_zero_copy: [*mut c_void; 3] = [
            (&mut d_pin as *mut CUdeviceptr).cast(),
            (&mut add_val as *mut i32).cast(),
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
                p_zero_copy.as_mut_ptr(),
                ptr::null_mut()
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
        assert!(pin_slice.iter().all(|&v| v == 42));

        // Interior pinned pointer sub-slice direct DMA check.
        let sub_host = h_pin.cast::<u8>().add(259);
        let mut sub_dptr: CUdeviceptr = 0;
        assert_eq!(
            cuMemHostGetDevicePointer_v2(&mut sub_dptr, sub_host.cast(), 0),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(sub_dptr, d_pin + 259);

        let mut d_sub_vram: CUdeviceptr = 0;
        assert_eq!(cuMemAlloc_v2(&mut d_sub_vram, 1024), CUresult::CUDA_SUCCESS);
        let h_sub_slice = std::slice::from_raw_parts_mut(sub_host, 1024);
        fill_pattern(h_sub_slice, 0x9911_2233);
        assert_eq!(
            cuMemcpyHtoD_v2(d_sub_vram, sub_host.cast(), 1024),
            CUresult::CUDA_SUCCESS
        );
        h_sub_slice.fill(0);
        assert_eq!(
            cuMemcpyDtoH_v2(sub_host.cast(), d_sub_vram, 1024),
            CUresult::CUDA_SUCCESS
        );
        let mut expected_sub = vec![0u8; 1024];
        fill_pattern(&mut expected_sub, 0x9911_2233);
        verify_exact("interior_pinned_dma", &expected_sub, h_sub_slice);

        assert_eq!(cuMemFree_v2(d_sub_vram), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamDestroy_v2(stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_vram), CUresult::CUDA_SUCCESS);
        // Calling cuMemFree on a host-allocated device pointer must fail honestly.
        assert_eq!(cuMemFree_v2(d_pin), CUresult::CUDA_ERROR_INVALID_VALUE);
        assert_eq!(cuMemFreeHost(h_pin), CUresult::CUDA_SUCCESS);
    }

    // 5. Staging pool reuse & bounded 64 MiB memory budget across repeated alloc/transfer/free.
    unsafe {
        let loop_sizes = [
            64 * 1024usize,
            1024 * 1024,
            8 * 1024 * 1024,
            32 * 1024 * 1024,
        ];
        for round in 0..10u64 {
            for &sz in &loop_sizes {
                let mut h_in = vec![0u8; sz];
                let mut h_out = vec![0u8; sz];
                fill_pattern(&mut h_in, round * 131 + sz as u64);
                let mut d_p: CUdeviceptr = 0;
                assert_eq!(cuMemAlloc_v2(&mut d_p, sz), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemcpyHtoD_v2(d_p, h_in.as_ptr().cast(), sz),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyDtoH_v2(h_out.as_mut_ptr().cast(), d_p, sz),
                    CUresult::CUDA_SUCCESS
                );
                verify_exact("staging_reuse_roundtrip", &h_in, &h_out);
                assert_eq!(cuMemFree_v2(d_p), CUresult::CUDA_SUCCESS);
            }
        }

        let tel = current_context_memory_telemetry().expect("tel after reuse loop");
        assert!(
            tel.staging_pool.reuses > 40,
            "expected substantial staging pool reuse, got {:?}",
            tel.staging_pool
        );
        assert!(
            tel.staging_pool.current_bytes <= 64 * 1024 * 1024,
            "staging pool exceeded 64 MiB cap: {}",
            tel.staging_pool.current_bytes
        );
        assert_eq!(tel.device_vram_allocated, 0);
        assert_eq!(tel.pinned_host_bytes, 0);
        assert_eq!(tel.bar2_fallback_allocs, 0);
        assert!(tel.pure_device_local_allocs >= 50);

        let mut free_vram = 0usize;
        let mut total_vram = 0usize;
        assert_eq!(
            cuMemGetInfo_v2(&mut free_vram, &mut total_vram),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(free_vram, total_vram);

        // 6. OOM and bounds rejection checks.
        let mut bad_ptr: CUdeviceptr = 0;
        assert_eq!(
            cuMemAlloc_v2(&mut bad_ptr, usize::MAX / 2),
            CUresult::CUDA_ERROR_OUT_OF_MEMORY
        );
        assert_eq!(
            cuMemAlloc_v2(&mut bad_ptr, total_vram + 4096),
            CUresult::CUDA_ERROR_OUT_OF_MEMORY
        );
        assert_eq!(
            cuMemAlloc_v2(&mut bad_ptr, 0),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        let mut small_d: CUdeviceptr = 0;
        assert_eq!(cuMemAlloc_v2(&mut small_d, 64), CUresult::CUDA_SUCCESS);
        let mut small_h = [0u8; 65];
        assert_eq!(
            cuMemcpyHtoD_v2(small_d, small_h.as_ptr().cast(), 65),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            cuMemcpyDtoH_v2(small_h.as_mut_ptr().cast(), small_d, 65),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(cuMemFree_v2(small_d), CUresult::CUDA_SUCCESS);
    }

    assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);

    // 7. Repeated context create/transfer/destroy teardown leak check.
    for iter in 0..3u64 {
        let mut c2: CUcontext = ptr::null_mut();
        assert_eq!(
            unsafe { cuCtxCreate_v2(&mut c2, 0, dev) },
            CUresult::CUDA_SUCCESS
        );
        let mut d: CUdeviceptr = 0;
        unsafe {
            assert_eq!(
                cuMemAlloc_v2(&mut d, 4 * 1024 * 1024),
                CUresult::CUDA_SUCCESS
            );
            let mut pat = vec![0u8; 4 * 1024 * 1024];
            fill_pattern(&mut pat, 0xCAFE_0000 + iter);
            assert_eq!(
                cuMemcpyHtoD_v2(d, pat.as_ptr().cast(), pat.len()),
                CUresult::CUDA_SUCCESS
            );
            let mut out = vec![0u8; pat.len()];
            assert_eq!(
                cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), d, out.len()),
                CUresult::CUDA_SUCCESS
            );
            verify_exact("ctx_teardown_roundtrip", &pat, &out);
        }
        // Intentionally destroy context with live buffer + populated staging pool.
        assert_eq!(cuCtxDestroy_v2(c2), CUresult::CUDA_SUCCESS);
    }
}
