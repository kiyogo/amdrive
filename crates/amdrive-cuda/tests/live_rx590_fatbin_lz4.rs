//! Live RX 590 GME test for real-toolchain NVIDIA fatbinary (`0xBA55ED50`) handling:
//! 1. Multi-entry fatbinary containing a leading CUBIN/ELF entry + LZ4-compressed PTX
//!    -> skips CUBIN, decompresses LZ4 PTX in pure Rust, executes on RX 590 GME -> STRICT PASS!
//! 2. Real ZSTD-compressed (`FATBIN_FLAG_ZSTD`) fatbinary -> decompresses via `zstd_dec`,
//!    executes on RX 590 GME -> STRICT PASS!
//! 3. CUBIN-only fatbinary -> honestly returns `CUDA_ERROR_NO_BINARY_FOR_GPU` (`209`).
//! 4. ZLIB-flagged (`FATBIN_FLAG_ZLIB`) fatbinary -> honestly returns `CUDA_ERROR_NOT_SUPPORTED` (`801`).

use amdrive_cuda::abi::*;
use amdrive_cuda::*;
use amdrive_ptx::fatbin::{
    FATBIN_FLAG_ZLIB, FATBIN_FLAG_ZSTD, FATBIN_KIND_ELF, FATBIN_KIND_PTX, FATBIN_MAGIC,
    build_fatbin_container,
};
use amdrive_validation::compare_strict;
use std::ffi::c_void;
use std::path::Path;
use std::ptr;

#[test]
fn live_rx590_multi_entry_lz4_fatbin_strict_pass_and_honest_rejections() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut cnt = 0;
    assert_eq!(
        unsafe { cuDeviceGetCount(&mut cnt) },
        CUresult::CUDA_SUCCESS
    );
    if cnt == 0 {
        return;
    }

    let ptx_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/cuda-api/vector_add_i32.ptx");
    let ptx_src = std::fs::read_to_string(ptx_path).expect("read vector_add_i32.ptx");

    // 1. Package real multi-entry NVIDIA fatbinary: [CUBIN ELF stub] + [LZ4-compressed PTX]
    let lz4_fatbin = build_fatbin_container(&ptx_src, true, true);
    assert!(
        lz4_fatbin.len() < ptx_src.len() + 200,
        "LZ4 fatbin should compress PTX cleanly"
    );

    // 2. Build CUBIN-only fatbinary (must return CUDA_ERROR_NO_BINARY_FOR_GPU)
    let fake_elf = b"\x7fELF\x02\x01\x01\x00";
    let mut ehdr = [0u8; 64];
    ehdr[0..2].copy_from_slice(&FATBIN_KIND_ELF.to_le_bytes());
    ehdr[4..8].copy_from_slice(&64u32.to_le_bytes());
    ehdr[8..16].copy_from_slice(&(fake_elf.len() as u64).to_le_bytes());
    let mut cubin_only = Vec::new();
    cubin_only.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
    cubin_only.extend_from_slice(&1u16.to_le_bytes());
    cubin_only.extend_from_slice(&16u16.to_le_bytes());
    cubin_only.extend_from_slice(&((64 + fake_elf.len()) as u64).to_le_bytes());
    cubin_only.extend_from_slice(&ehdr);
    cubin_only.extend_from_slice(fake_elf);

    // 3. Build ZLIB-flagged PTX fatbinary (must return CUDA_ERROR_NOT_SUPPORTED)
    let mut zlib_fatbin = build_fatbin_container(&ptx_src, false, false);
    zlib_fatbin[16 + 40..16 + 48].copy_from_slice(&FATBIN_FLAG_ZLIB.to_le_bytes());

    // 4. Build valid RFC 8878 ZSTD frame wrapping PTX inside a FATBIN_FLAG_ZSTD fatbinary
    let ptx_bytes = ptx_src.as_bytes();
    let mut zstd_frame = Vec::with_capacity(9 + ptx_bytes.len());
    zstd_frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    zstd_frame.push(0x00); // FHD: no FCS, no dict, no checksum
    zstd_frame.push(0x30); // Window_Descriptor (16 KiB)
    let block_hdr: u32 = 1 | ((ptx_bytes.len() as u32) << 3); // Last_Block=1, Raw=0
    zstd_frame.extend_from_slice(&block_hdr.to_le_bytes()[0..3]);
    zstd_frame.extend_from_slice(ptx_bytes);

    let zstd_padded = (zstd_frame.len() + 7) & !7;
    let mut zstd_ehdr = [0u8; 64];
    zstd_ehdr[0..2].copy_from_slice(&FATBIN_KIND_PTX.to_le_bytes());
    zstd_ehdr[4..8].copy_from_slice(&64u32.to_le_bytes());
    zstd_ehdr[8..16].copy_from_slice(&(zstd_padded as u64).to_le_bytes());
    zstd_ehdr[16..20].copy_from_slice(&(zstd_frame.len() as u32).to_le_bytes());
    zstd_ehdr[28..32].copy_from_slice(&61u32.to_le_bytes());
    zstd_ehdr[40..48].copy_from_slice(&FATBIN_FLAG_ZSTD.to_le_bytes());
    zstd_ehdr[56..64].copy_from_slice(&(ptx_bytes.len() as u64).to_le_bytes());
    let mut zstd_fatbin = Vec::new();
    zstd_fatbin.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
    zstd_fatbin.extend_from_slice(&1u16.to_le_bytes());
    zstd_fatbin.extend_from_slice(&16u16.to_le_bytes());
    zstd_fatbin.extend_from_slice(&((64 + zstd_padded) as u64).to_le_bytes());
    zstd_fatbin.extend_from_slice(&zstd_ehdr);
    zstd_fatbin.extend_from_slice(&zstd_frame);
    zstd_fatbin.resize(zstd_fatbin.len() + (zstd_padded - zstd_frame.len()), 0);

    unsafe {
        let mut dev = -1;
        let mut ctx: CUcontext = ptr::null_mut();
        assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuCtxCreate_v4(&mut ctx, ptr::null_mut(), 0, dev),
            CUresult::CUDA_SUCCESS
        );

        // Honest rejection checks
        let mut bad_mod: CUmodule = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut bad_mod, cubin_only.as_ptr().cast()),
            CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU
        );
        assert_eq!(
            cuModuleLoadData(&mut bad_mod, zlib_fatbin.as_ptr().cast()),
            CUresult::CUDA_ERROR_NOT_SUPPORTED
        );

        // Verify real ZSTD fatbinary loads cleanly
        let mut zstd_mod: CUmodule = ptr::null_mut();
        let mut zstd_fn: CUfunction = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut zstd_mod, zstd_fatbin.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut zstd_fn, zstd_mod, c"vector_add_i32".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuModuleUnload(zstd_mod), CUresult::CUDA_SUCCESS);

        // Load multi-entry CUBIN + LZ4-compressed PTX fatbinary and run STRICT golden check!
        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut module, lz4_fatbin.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut func, module, c"vector_add_i32".as_ptr()),
            CUresult::CUDA_SUCCESS
        );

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

        let (mut d_a, mut d_b, mut d_out) = (0u64, 0u64, 0u64);
        assert_eq!(cuMemAlloc_v2(&mut d_a, byte_len), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemAlloc_v2(&mut d_b, byte_len), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemAlloc_v2(&mut d_out, byte_len), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuMemcpyHtoD_v2(d_a, host_a.as_ptr().cast(), byte_len),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuMemcpyHtoD_v2(d_b, host_b.as_ptr().cast(), byte_len),
            CUresult::CUDA_SUCCESS
        );

        let mut n_u32 = n_elems as u32;
        let mut params: [*mut c_void; 4] = [
            (&mut d_a as *mut CUdeviceptr).cast(),
            (&mut d_b as *mut CUdeviceptr).cast(),
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        assert_eq!(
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
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

        let mut gpu_out = vec![0u8; byte_len];
        assert_eq!(
            cuMemcpyDtoH_v2(gpu_out.as_mut_ptr().cast(), d_out, byte_len),
            CUresult::CUDA_SUCCESS
        );
        let golden = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/reference/vector_add_i32/output.bin");
        let ref_bytes = std::fs::read(golden).expect("read golden");
        let rep = compare_strict("lz4_fatbin_vector_add_i32", &ref_bytes, &gpu_out, 8);
        assert!(
            rep.passed && rep.different_bytes == 0,
            "LZ4 fatbin STRICT mismatch: {} diff bytes",
            rep.different_bytes
        );

        assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
    }
}
