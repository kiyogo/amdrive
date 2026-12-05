//! Phase IV Wave-2 live RX 590 GME runtime wiring verification:
//! - Initialized `.global` / `.const` LUTs + `cuModuleGetGlobal_v2`
//! - Static + Dynamic `.extern .shared` (`SpecId=0` `VkSpecializationInfo`)
//! - `ArgAbi::StorageBuffer` (`>128B`: 144B, 256B, 512B parameter buffers)
//! - `mov.b64` `{lo,hi}` pack/unpack, `setp.ltu.f32`, irreducible CFG state machine
//! - Real compressed ZSTD fatbinary (`FATBIN_FLAG_ZSTD`)
//! - Real `cuModuleLoadData` pass-rate scan across host `libggml-cuda.so` 150 fatbins (if present).

use amdrive_cuda::abi::*;
use amdrive_cuda::*;
use amdrive_ptx::fatbin::{FATBIN_FLAG_ZSTD, FATBIN_KIND_PTX, FATBIN_MAGIC};
use amdrive_validation::compare_strict;
use std::ffi::c_void;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::ptr;

const GLOBALS_AND_FEATURES_PTX: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_61\n",
    ".address_size 64\n",
    ".const .align 4 .u32 c_lut[4] = {10, 20, 30, 40};\n",
    ".global .align 4 .u32 g_bias = 7;\n",
    ".extern .shared .align 4 .b8 dyn_smem[];\n",
    ".visible .entry lut_and_dyn_shared(\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<10>;\n",
    "    .reg .u64 %rd<8>;\n",
    "    .shared .align 4 .u32 s_static[4];\n",
    "    ld.param.u64 %rd1, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %tid.x;\n",
    "    setp.ge.u32 %p1, %r2, %r1;\n",
    "    @%p1 bra L_EXIT;\n",
    "    and.b32 %r3, %r2, 3;\n",
    "    mul.wide.u32 %rd2, %r3, 4;\n",
    "    mov.u64 %rd3, c_lut;\n",
    "    add.u64 %rd3, %rd3, %rd2;\n",
    "    ld.const.u32 %r4, [%rd3];\n",
    "    mov.u64 %rd4, g_bias;\n",
    "    ld.global.u32 %r5, [%rd4];\n",
    "    add.s32 %r6, %r4, %r5;\n",
    "    mov.u64 %rd5, s_static;\n",
    "    add.u64 %rd5, %rd5, %rd2;\n",
    "    st.shared.u32 [%rd5], %r6;\n",
    "    mov.u64 %rd6, dyn_smem;\n",
    "    mul.wide.u32 %rd7, %r2, 4;\n",
    "    add.u64 %rd6, %rd6, %rd7;\n",
    "    st.shared.u32 [%rd6], %r6;\n",
    "    bar.sync 0;\n",
    "    ld.shared.u32 %r7, [%rd6];\n",
    "    cvta.to.global.u64 %rd1, %rd1;\n",
    "    add.u64 %rd1, %rd1, %rd7;\n",
    "    st.global.u32 [%rd1], %r7;\n",
    "L_EXIT:\n",
    "    ret;\n",
    "}\n",
    ".visible .entry pack_setp_irred(\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_lo,\n",
    "    .param .u32 p_hi,\n",
    "    .param .f32 p_a,\n",
    "    .param .f32 p_b\n",
    ") {\n",
    "    .reg .pred %p<3>;\n",
    "    .reg .u32 %r<8>;\n",
    "    .reg .u64 %rd<4>;\n",
    "    .reg .f32 %f<3>;\n",
    "    ld.param.u64 %rd1, [p_out];\n",
    "    ld.param.u32 %r1, [p_lo];\n",
    "    ld.param.u32 %r2, [p_hi];\n",
    "    ld.param.f32 %f1, [p_a];\n",
    "    ld.param.f32 %f2, [p_b];\n",
    "    mov.b64 %rd2, {%r1, %r2};\n",
    "    mov.b64 {%r3, %r4}, %rd2;\n",
    "    setp.ltu.f32 %p1, %f1, %f2;\n",
    "    selp.u32 %r5, 1, 0, %p1;\n",
    "    mov.u32 %r6, 0;\n",
    "    setp.eq.u32 %p2, %r5, 1;\n",
    "    @%p2 bra L_EVEN;\n",
    "L_ODD:\n",
    "    add.s32 %r6, %r6, 100;\n",
    "    setp.lt.s32 %p2, %r6, 150;\n",
    "    @%p2 bra L_JOIN;\n",
    "L_EVEN:\n",
    "    add.s32 %r6, %r6, 5;\n",
    "    setp.lt.s32 %p2, %r6, 10;\n",
    "    @%p2 bra L_ODD;\n",
    "L_JOIN:\n",
    "    add.s32 %r7, %r3, %r4;\n",
    "    add.s32 %r7, %r7, %r6;\n",
    "    cvta.to.global.u64 %rd3, %rd1;\n",
    "    st.global.u32 [%rd3], %r7;\n",
    "    ret;\n",
    "}\n\0"
)
.as_bytes();

fn build_large_param_sum_ptx(num_u64_args: usize) -> Vec<u8> {
    let mut s = String::from(
        ".version 7.0\n.target sm_61\n.address_size 64\n.visible .entry sum_many_u64(\n    .param .u64 p_out,\n",
    );
    for i in 0..num_u64_args {
        let comma = if i + 1 < num_u64_args { "," } else { "" };
        s.push_str(&format!("    .param .u64 p_v{i}{comma}\n"));
    }
    s.push_str(
        ") {\n    .reg .u64 %rd<4>;\n    ld.param.u64 %rd1, [p_out];\n    mov.u64 %rd2, 0;\n",
    );
    for i in 0..num_u64_args {
        s.push_str(&format!(
            "    ld.param.u64 %rd3, [p_v{i}];\n    add.u64 %rd2, %rd2, %rd3;\n"
        ));
    }
    s.push_str(
        "    cvta.to.global.u64 %rd1, %rd1;\n    st.global.u64 [%rd1], %rd2;\n    ret;\n}\n\0",
    );
    s.into_bytes()
}

#[test]
fn live_rx590_phase4_globals_dyn_shared_large_args_zstd_and_irred() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut cnt = 0;
    assert_eq!(
        unsafe { cuDeviceGetCount(&mut cnt) },
        CUresult::CUDA_SUCCESS
    );
    if cnt == 0 {
        return;
    }

    unsafe {
        let mut dev = -1;
        let mut ctx: CUcontext = ptr::null_mut();
        assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxCreate_v2(&mut ctx, 0, dev), CUresult::CUDA_SUCCESS);

        // 1. Module globals + cuModuleGetGlobal_v2 + SpecId=0 dynamic shared + pack/setp/irred
        let mut module: CUmodule = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut module, GLOBALS_AND_FEATURES_PTX.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );

        let mut g_bias_ptr: CUdeviceptr = 0;
        let mut g_bias_sz = 0usize;
        assert_eq!(
            cuModuleGetGlobal_v2(&mut g_bias_ptr, &mut g_bias_sz, module, c"g_bias".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(g_bias_sz, 4);
        assert_ne!(g_bias_ptr, 0);
        let mut init_bias = 0u32;
        assert_eq!(
            cuMemcpyDtoH_v2((&mut init_bias as *mut u32).cast(), g_bias_ptr, 4),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(init_bias, 7);

        let mut fn_lut: CUfunction = ptr::null_mut();
        let mut fn_irred: CUfunction = ptr::null_mut();
        assert_eq!(
            cuModuleGetFunction(&mut fn_lut, module, c"lut_and_dyn_shared".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_irred, module, c"pack_setp_irred".as_ptr()),
            CUresult::CUDA_SUCCESS
        );

        let n = 64usize;
        let mut d_out: CUdeviceptr = 0;
        assert_eq!(cuMemAlloc_v2(&mut d_out, n * 4), CUresult::CUDA_SUCCESS);
        let mut n_u32 = n as u32;
        let mut params: [*mut c_void; 2] = [
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];

        // Exceeding 64 KiB LDS (static + dynamic) must fail cleanly
        assert_eq!(
            cuLaunchKernel(
                fn_lut,
                1,
                1,
                1,
                64,
                1,
                1,
                65_536,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );

        // Launch with exact dynamic shared memory = 64 * 4 = 256 bytes
        assert_eq!(
            cuLaunchKernel(
                fn_lut,
                1,
                1,
                1,
                64,
                1,
                1,
                (n * 4) as u32,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
        let mut h_out = vec![0u32; n];
        assert_eq!(
            cuMemcpyDtoH_v2(h_out.as_mut_ptr().cast(), d_out, n * 4),
            CUresult::CUDA_SUCCESS
        );
        let expected_lut: Vec<u32> = (0..n).map(|i| [10, 20, 30, 40][i & 3] + 7).collect();
        let rep = compare_strict(
            "globals_and_dyn_shared",
            std::slice::from_raw_parts(expected_lut.as_ptr().cast(), n * 4),
            std::slice::from_raw_parts(h_out.as_ptr().cast(), n * 4),
            8,
        );
        assert!(rep.passed && rep.different_bytes == 0);

        // Run pack_setp_irred with NaN (unordered -> setp.ltu is true? Wait: setp.ltu is true if unordered or lt!)
        let mut lo = 12u32;
        let mut hi = 30u32;
        let mut a = f32::NAN;
        let mut b = 1.0f32;
        let mut p2: [*mut c_void; 5] = [
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut lo as *mut u32).cast(),
            (&mut hi as *mut u32).cast(),
            (&mut a as *mut f32).cast(),
            (&mut b as *mut f32).cast(),
        ];
        assert_eq!(
            cuLaunchKernel(
                fn_irred,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                ptr::null_mut(),
                p2.as_mut_ptr(),
                ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
        let mut irred_out = 0u32;
        assert_eq!(
            cuMemcpyDtoH_v2((&mut irred_out as *mut u32).cast(), d_out, 4),
            CUresult::CUDA_SUCCESS
        );
        // p_a=NaN <u p_b=1.0 => true => L_EVEN (+5) => <10 => L_ODD (+100) => 105 + 12 + 30 = 147!
        assert_eq!(irred_out, 147);

        assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
        assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);

        // 2. Large argument buffers (>128B: 144B = 18 u64s, 256B = 32 u64s, 512B = 64 u64s)
        for num_u64 in [17usize, 31usize, 63usize] {
            let ptx_big = build_large_param_sum_ptx(num_u64);
            let mut m_big: CUmodule = ptr::null_mut();
            let mut f_big: CUfunction = ptr::null_mut();
            assert_eq!(
                cuModuleLoadData(&mut m_big, ptx_big.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut f_big, m_big, c"sum_many_u64".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            let mut d_sum: CUdeviceptr = 0;
            assert_eq!(cuMemAlloc_v2(&mut d_sum, 8), CUresult::CUDA_SUCCESS);
            let mut vals: Vec<u64> = (1..=num_u64 as u64).map(|x| x * 1000).collect();
            let exp_sum: u64 = vals.iter().sum();
            let mut arg_ptrs: Vec<*mut c_void> = Vec::with_capacity(1 + num_u64);
            arg_ptrs.push((&mut d_sum as *mut CUdeviceptr).cast());
            for v in &mut vals {
                arg_ptrs.push((v as *mut u64).cast());
            }
            assert_eq!(
                cuLaunchKernel(
                    f_big,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    arg_ptrs.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let mut got_sum = 0u64;
            assert_eq!(
                cuMemcpyDtoH_v2((&mut got_sum as *mut u64).cast(), d_sum, 8),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                got_sum, exp_sum,
                "large StorageBuffer arg ABI mismatch for {num_u64} u64s"
            );
            assert_eq!(cuMemFree_v2(d_sum), CUresult::CUDA_SUCCESS);
            assert_eq!(cuModuleUnload(m_big), CUresult::CUDA_SUCCESS);
        }

        // 3. Real ZSTD-compressed fatbinary (via /usr/bin/zstd if available)
        if Path::new("/usr/bin/zstd").exists() {
            let ptx_path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/cuda-api/vector_add_i32.ptx");
            let ptx_bytes = std::fs::read(ptx_path).expect("ptx");
            let mut child = Command::new("/usr/bin/zstd")
                .args(["-19", "-c"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn zstd");
            child
                .stdin
                .as_mut()
                .expect("stdin")
                .write_all(&ptx_bytes)
                .expect("write");
            let out = child.wait_with_output().expect("wait");
            assert!(out.status.success());
            let comp = &out.stdout;
            let padded = (comp.len() + 7) & !7;
            let mut ehdr = [0u8; 64];
            ehdr[0..2].copy_from_slice(&FATBIN_KIND_PTX.to_le_bytes());
            ehdr[4..8].copy_from_slice(&64u32.to_le_bytes());
            ehdr[8..16].copy_from_slice(&(padded as u64).to_le_bytes());
            ehdr[16..20].copy_from_slice(&(comp.len() as u32).to_le_bytes());
            ehdr[28..32].copy_from_slice(&61u32.to_le_bytes());
            ehdr[40..48].copy_from_slice(&FATBIN_FLAG_ZSTD.to_le_bytes());
            ehdr[56..64].copy_from_slice(&(ptx_bytes.len() as u64).to_le_bytes());
            let mut zfb = Vec::new();
            zfb.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
            zfb.extend_from_slice(&1u16.to_le_bytes());
            zfb.extend_from_slice(&16u16.to_le_bytes());
            zfb.extend_from_slice(&((64 + padded) as u64).to_le_bytes());
            zfb.extend_from_slice(&ehdr);
            zfb.extend_from_slice(comp);
            zfb.resize(zfb.len() + (padded - comp.len()), 0);

            let mut zm: CUmodule = ptr::null_mut();
            let mut zf: CUfunction = ptr::null_mut();
            assert_eq!(
                cuModuleLoadData(&mut zm, zfb.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut zf, zm, c"vector_add_i32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuModuleUnload(zm), CUresult::CUDA_SUCCESS);
        }

        assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
    }
}

#[test]
fn live_rx590_scan_libggml_cuda_150_modules_cu_module_load_data() {
    let so_path = Path::new(
        "/home/ngson/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.83.0/libggml-cuda.so",
    );
    if !so_path.exists() {
        return;
    }
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut cnt = 0;
    assert_eq!(
        unsafe { cuDeviceGetCount(&mut cnt) },
        CUresult::CUDA_SUCCESS
    );
    if cnt == 0 {
        return;
    }

    let bytes = std::fs::read(so_path).expect("read libggml-cuda.so");
    // Locate .nv_fatbin containers by magic 0xBA55ED50 (aligned to 8 bytes)
    let mut containers: Vec<&[u8]> = Vec::new();
    let mut off = 0usize;
    while off + 16 <= bytes.len() {
        if u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            == FATBIN_MAGIC
            && u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]) == 1
            && u16::from_le_bytes([bytes[off + 6], bytes[off + 7]]) == 16
        {
            let fat_sz = u64::from_le_bytes([
                bytes[off + 8],
                bytes[off + 9],
                bytes[off + 10],
                bytes[off + 11],
                bytes[off + 12],
                bytes[off + 13],
                bytes[off + 14],
                bytes[off + 15],
            ]) as usize;
            if fat_sz > 0 && off + 16 + fat_sz <= bytes.len() {
                containers.push(&bytes[off..off + 16 + fat_sz]);
                off += (16 + fat_sz + 7) & !7;
                continue;
            }
        }
        off += 8;
    }

    let mut dev = -1;
    let mut ctx: CUcontext = ptr::null_mut();
    unsafe {
        assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxCreate_v2(&mut ctx, 0, dev), CUresult::CUDA_SUCCESS);
    }

    let mut load_pass = 0usize;
    let mut load_fail = 0usize;
    for (idx, fb) in containers.iter().enumerate() {
        let mut m: CUmodule = ptr::null_mut();
        let rc = unsafe { cuModuleLoadData(&mut m, fb.as_ptr().cast()) };
        if rc == CUresult::CUDA_SUCCESS {
            load_pass += 1;
            assert_eq!(cuModuleUnload(m), CUresult::CUDA_SUCCESS);
        } else {
            load_fail += 1;
            if load_fail <= 10 {
                eprintln!("libggml-cuda mod_{idx:03} cuModuleLoadData failed: {rc:?}");
            }
        }
    }
    eprintln!(
        "libggml-cuda.so 150-module cuModuleLoadData gate: total={} MODULE_LOAD_PASS={} FAIL={}",
        containers.len(),
        load_pass,
        load_fail
    );
    assert!(
        load_pass >= 140,
        "expected >=140/150 libggml-cuda.so modules to pass cuModuleLoadData, got {load_pass}/{}",
        containers.len()
    );
    assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
}
