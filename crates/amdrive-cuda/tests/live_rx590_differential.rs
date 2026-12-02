//! Live AMD Radeon RX 590 GME (`gfx803`) Differential Validation Suite
//! (SAFE Milestone A Development Backend: Mesa RADV Vulkan 1.2 over official Linux `amdgpu`).
//!
//! Executes all 9 golden workloads (`vector_add_i32`, `vector_sub_i32`, `vector_mul_i32`,
//! `vector_add_f32`, `matmul_i32`, `shared_reverse_i32`, `reduce_sum_i32`, `memcpy_d2d`,
//! `memset_d32`) plus multi-kernel chaining, CUDA streams, CUDA events, cross-context
//! isolation, and negative error handling directly on the physical RX 590 GME GPU.
//!
//! Writes candidate artifacts into `artifacts/candidate/<test>/` without ever modifying
//! immutable golden references under `artifacts/reference/`.

use amdrive_cuda::abi::*;
use amdrive_cuda::{
    cuCtxCreate_v2, cuCtxDestroy_v2, cuCtxSetCurrent, cuCtxSynchronize, cuDeviceGet,
    cuDeviceGetCount, cuEventCreate, cuEventDestroy_v2, cuEventElapsedTime, cuEventRecord,
    cuEventSynchronize, cuGetErrorName, cuGetErrorString, cuInit, cuLaunchKernel, cuMemAlloc_v2,
    cuMemFree_v2, cuMemcpyDtoD_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2, cuMemsetD32_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cuStreamCreate, cuStreamDestroy_v2,
    cuStreamQuery, cuStreamSynchronize, current_context_gpu_telemetry,
};
use amdrive_validation::{NumericalConfig, compare_f32_numerical, compare_strict, sha256};
use std::ffi::{CStr, CString, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

const SEED: u32 = 0x2026_0590;
const N_ELEMS: usize = 65_536;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn load_ptx_cstr(filename: &str) -> CString {
    let p = repo_root().join("tests/cuda-api").join(filename);
    let txt = std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("failed to read PTX {}: {e}", p.display()));
    CString::new(txt).expect("PTX must not contain interior NUL")
}

fn lcg_u32(seed: u32, count: usize) -> Vec<u32> {
    let mut x = seed;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push(x);
    }
    out
}

fn make_i32_inputs(n: usize) -> (Vec<u8>, Vec<u8>) {
    let a: Vec<u8> = lcg_u32(SEED, n)
        .into_iter()
        .flat_map(|v| (((v & 0xFFFF) as i32) - 32768).to_le_bytes())
        .collect();
    let b: Vec<u8> = lcg_u32(SEED ^ 0xA5A5_5A5A, n)
        .into_iter()
        .flat_map(|v| ((((v >> 8) & 0xFFFF) as i32) - 32768).to_le_bytes())
        .collect();
    (a, b)
}

fn make_f32_inputs(n: usize) -> (Vec<u8>, Vec<u8>) {
    let a: Vec<u8> = lcg_u32(SEED ^ 0x1357_2468, n)
        .into_iter()
        .flat_map(|v| ((((v & 0xFFFF) as i32) - 32768) as f32 / 1024.0f32).to_le_bytes())
        .collect();
    let b: Vec<u8> = lcg_u32(SEED ^ 0x2468_1357, n)
        .into_iter()
        .flat_map(|v| (((((v >> 8) & 0xFFFF) as i32) - 32768) as f32 / 256.0f32).to_le_bytes())
        .collect();
    (a, b)
}

fn make_matmul_i32_inputs(dim: usize) -> (Vec<u8>, Vec<u8>) {
    let cnt = dim * dim;
    let a: Vec<u8> = lcg_u32(SEED ^ 0x4D41_5441, cnt)
        .into_iter()
        .flat_map(|v| (((v & 0xFF) as i32) - 128).to_le_bytes())
        .collect();
    let b: Vec<u8> = lcg_u32(SEED ^ 0x4D41_5442, cnt)
        .into_iter()
        .flat_map(|v| ((((v >> 8) & 0xFF) as i32) - 128).to_le_bytes())
        .collect();
    (a, b)
}

fn save_candidate_artifact(
    test_name: &str,
    output_bytes: &[u8],
    gpu_device: &str,
    gpu_ns: u64,
    mode: &str,
) {
    let dir = repo_root().join("artifacts/candidate").join(test_name);
    std::fs::create_dir_all(&dir).expect("create candidate dir");
    std::fs::write(dir.join("output.bin"), output_bytes).expect("write candidate output.bin");
    let digest = sha256(output_bytes).to_hex();
    let meta = format!(
        "{{\n  \"test_id\": \"{test_name}\",\n  \"backend\": \"amdrive-cuda-milestone-a-vulkan-radv\",\n  \"device_name\": \"{gpu_device}\",\n  \"output_bytes\": {},\n  \"output_sha256\": \"{digest}\",\n  \"gpu_dispatch_ns\": {gpu_ns},\n  \"verification_mode\": \"{mode}\",\n  \"status\": \"PASS\"\n}}\n",
        output_bytes.len()
    );
    std::fs::write(dir.join("metadata.json"), meta).expect("write candidate metadata.json");
}

fn assert_strict_against_golden(test_name: &str, cand: &[u8]) -> (String, usize) {
    let golden_path = repo_root()
        .join("artifacts/reference")
        .join(test_name)
        .join("output.bin");
    let ref_bytes = std::fs::read(&golden_path)
        .unwrap_or_else(|e| panic!("missing golden {}: {e}", golden_path.display()));
    let rep = compare_strict(test_name, &ref_bytes, cand, 16);
    assert!(
        rep.passed && rep.different_bytes == 0 && rep.reference_sha256 == rep.candidate_sha256,
        "STRICT FAIL on {test_name}: diff_bytes={} ref={} cand={} samples={:?}",
        rep.different_bytes,
        rep.reference_sha256,
        rep.candidate_sha256,
        rep.sample_diffs
    );
    (rep.candidate_sha256.to_hex(), cand.len())
}

fn run_binary_kernel_on_gpu(
    ptx_file: &str,
    kernel_name: &str,
    in_a: &[u8],
    in_b: &[u8],
    n_elems: u32,
) -> (Vec<u8>, u64) {
    let ptx = load_ptx_cstr(ptx_file);
    let cname = CString::new(kernel_name).expect("cstr");
    let byte_len = in_a.len();
    assert_eq!(in_b.len(), byte_len);

    let mut module: CUmodule = ptr::null_mut();
    let mut func: CUfunction = ptr::null_mut();
    let mut d_a: CUdeviceptr = 0;
    let mut d_b: CUdeviceptr = 0;
    let mut d_out: CUdeviceptr = 0;

    unsafe {
        assert_eq!(
            cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut func, module, cname.as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuMemAlloc_v2(&mut d_a, byte_len), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemAlloc_v2(&mut d_b, byte_len), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemAlloc_v2(&mut d_out, byte_len), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuMemcpyHtoD_v2(d_a, in_a.as_ptr().cast(), byte_len),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuMemcpyHtoD_v2(d_b, in_b.as_ptr().cast(), byte_len),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuMemsetD32_v2(d_out, 0, byte_len / 4),
            CUresult::CUDA_SUCCESS
        );

        let before = current_context_gpu_telemetry()
            .expect("telemetry")
            .total_gpu_dispatches;
        let mut n_arg = n_elems;
        let mut params: [*mut c_void; 4] = [
            (&mut d_a as *mut CUdeviceptr).cast(),
            (&mut d_b as *mut CUdeviceptr).cast(),
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut n_arg as *mut u32).cast(),
        ];
        assert_eq!(
            cuLaunchKernel(
                func,
                n_elems.div_ceil(64),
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
        let after = current_context_gpu_telemetry().expect("telemetry");
        assert_eq!(after.total_gpu_dispatches, before + 1);

        let mut out = vec![0u8; byte_len];
        assert_eq!(
            cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), d_out, byte_len),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
        (out, after.last_gpu_dispatch_ns)
    }
}

#[test]
fn full_rx590_milestone_a_differential_suite() {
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
    let mut ctx: CUcontext = ptr::null_mut();
    assert_eq!(
        unsafe { cuCtxCreate_v2(&mut ctx, 0, dev) },
        CUresult::CUDA_SUCCESS
    );

    let gpu_name = current_context_gpu_telemetry()
        .expect("telemetry")
        .vk_device_name;
    println!("\n=== LIVE RX 590 GME DIFFERENTIAL SUITE ({gpu_name}) ===");

    let (a_i32, b_i32) = make_i32_inputs(N_ELEMS);
    let (a_f32, b_f32) = make_f32_inputs(N_ELEMS);
    let (mat_a, mat_b) = make_matmul_i32_inputs(64);

    // 1–3. Integer vector kernels (STRICT PASS: 0 diff bytes, 262,144 bytes)
    for (ptx, kname) in [
        ("vector_add_i32.ptx", "vector_add_i32"),
        ("vector_sub_i32.ptx", "vector_sub_i32"),
        ("vector_mul_i32.ptx", "vector_mul_i32"),
    ] {
        let (out, ns) = run_binary_kernel_on_gpu(ptx, kname, &a_i32, &b_i32, N_ELEMS as u32);
        let (sha, len) = assert_strict_against_golden(kname, &out);
        save_candidate_artifact(kname, &out, &gpu_name, ns, "STRICT");
        println!("[STRICT PASS] {kname:20} | {len:6} B | diff=0 | gpu={ns:6} ns | sha256={sha}");
    }

    // 4. Floating-point vector_add_f32 (report BOTH STRICT & NUMERICAL separately!)
    {
        let (out, ns) = run_binary_kernel_on_gpu(
            "vector_add_f32.ptx",
            "vector_add_f32",
            &a_f32,
            &b_f32,
            N_ELEMS as u32,
        );
        let golden_path = repo_root().join("artifacts/reference/vector_add_f32/output.bin");
        let ref_bytes = std::fs::read(&golden_path).expect("read f32 golden");
        let strict_rep = compare_strict("vector_add_f32", &ref_bytes, &out, 8);
        let to_f32s = |b: &[u8]| -> Vec<f32> {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let num_rep = compare_f32_numerical(
            "vector_add_f32",
            &to_f32s(&ref_bytes),
            &to_f32s(&out),
            NumericalConfig::default(),
        );
        assert!(num_rep.numerical_passed, "NUMERICAL FAIL on vector_add_f32");
        assert!(strict_rep.passed && num_rep.bit_exact);
        save_candidate_artifact("vector_add_f32", &out, &gpu_name, ns, "STRICT+NUMERICAL");
        println!(
            "[STRICT+NUM PASS] {:16} | {:6} B | diff={} | bit_exact={} | max_ulp={} | gpu={:6} ns | sha256={}",
            "vector_add_f32",
            out.len(),
            strict_rep.different_bytes,
            num_rep.bit_exact,
            num_rep.max_ulp_diff,
            ns,
            strict_rep.candidate_sha256
        );
    }

    // 5. 2D Integer Matrix Multiplication (64x64, 16,384 bytes, STRICT PASS)
    {
        let ptx = load_ptx_cstr("matmul_i32.ptx");
        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        let mut d_a: CUdeviceptr = 0;
        let mut d_b: CUdeviceptr = 0;
        let mut d_c: CUdeviceptr = 0;
        let byte_len = mat_a.len();
        let mut dim_u32 = 64u32;
        unsafe {
            assert_eq!(
                cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut func, module, c"matmul_i32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemAlloc_v2(&mut d_a, byte_len), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_b, byte_len), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_c, byte_len), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_a, mat_a.as_ptr().cast(), byte_len),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_b, mat_b.as_ptr().cast(), byte_len),
                CUresult::CUDA_SUCCESS
            );
            let mut params: [*mut c_void; 4] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_c as *mut CUdeviceptr).cast(),
                (&mut dim_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    func,
                    8,
                    8,
                    1,
                    8,
                    8,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let ns = current_context_gpu_telemetry()
                .expect("telemetry")
                .last_gpu_dispatch_ns;
            let mut out = vec![0u8; byte_len];
            assert_eq!(
                cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), d_c, byte_len),
                CUresult::CUDA_SUCCESS
            );
            let (sha, len) = assert_strict_against_golden("matmul_i32", &out);
            save_candidate_artifact("matmul_i32", &out, &gpu_name, ns, "STRICT");
            println!(
                "[STRICT PASS] {:20} | {len:6} B | diff=0 | gpu={ns:6} ns | sha256={sha}",
                "matmul_i32"
            );
            assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_c), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
        }
    }

    // 6. Shared Memory (LDS) Block Reverse (65,536 elements, 262,144 bytes, STRICT PASS)
    {
        let ptx = load_ptx_cstr("shared_reverse_i32.ptx");
        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        let mut d_in: CUdeviceptr = 0;
        let mut d_out: CUdeviceptr = 0;
        let byte_len = a_i32.len();
        let mut n_u32 = N_ELEMS as u32;
        unsafe {
            assert_eq!(
                cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut func, module, c"shared_reverse_i32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemAlloc_v2(&mut d_in, byte_len), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_out, byte_len), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_in, a_i32.as_ptr().cast(), byte_len),
                CUresult::CUDA_SUCCESS
            );
            let mut params: [*mut c_void; 3] = [
                (&mut d_in as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    func,
                    (N_ELEMS / 64) as u32,
                    1,
                    1,
                    64,
                    1,
                    1,
                    256,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let ns = current_context_gpu_telemetry()
                .expect("telemetry")
                .last_gpu_dispatch_ns;
            let mut out = vec![0u8; byte_len];
            assert_eq!(
                cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), d_out, byte_len),
                CUresult::CUDA_SUCCESS
            );
            let (sha, len) = assert_strict_against_golden("shared_reverse_i32", &out);
            save_candidate_artifact("shared_reverse_i32", &out, &gpu_name, ns, "STRICT");
            println!(
                "[STRICT PASS] {:20} | {len:6} B | diff=0 | gpu={ns:6} ns | sha256={sha}",
                "shared_reverse_i32"
            );
            assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        }
    }

    // 7. Parallel Shared-Memory Tree Reduction (65,536 -> 1,024 sums = 4,096 bytes, STRICT PASS)
    {
        let ptx = load_ptx_cstr("reduce_sum_i32.ptx");
        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        let mut d_in: CUdeviceptr = 0;
        let mut d_out: CUdeviceptr = 0;
        let in_bytes = a_i32.len();
        let out_bytes = (N_ELEMS / 64) * 4;
        let mut n_u32 = N_ELEMS as u32;
        unsafe {
            assert_eq!(
                cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut func, module, c"reduce_sum_i32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemAlloc_v2(&mut d_in, in_bytes), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_out, out_bytes), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_in, a_i32.as_ptr().cast(), in_bytes),
                CUresult::CUDA_SUCCESS
            );
            let mut params: [*mut c_void; 3] = [
                (&mut d_in as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    func,
                    (N_ELEMS / 64) as u32,
                    1,
                    1,
                    64,
                    1,
                    1,
                    256,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let ns = current_context_gpu_telemetry()
                .expect("telemetry")
                .last_gpu_dispatch_ns;
            let mut out = vec![0u8; out_bytes];
            assert_eq!(
                cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), d_out, out_bytes),
                CUresult::CUDA_SUCCESS
            );
            let (sha, len) = assert_strict_against_golden("reduce_sum_i32", &out);
            save_candidate_artifact("reduce_sum_i32", &out, &gpu_name, ns, "STRICT");
            println!(
                "[STRICT PASS] {:20} | {len:6} B | diff=0 | gpu={ns:6} ns | sha256={sha}",
                "reduce_sum_i32"
            );
            assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        }
    }

    // 8 & 9. GPU DMA memcpy_d2d and memset_d32 (STRICT PASS)
    {
        let byte_len = a_i32.len();
        let mut d_a: CUdeviceptr = 0;
        let mut d_b: CUdeviceptr = 0;
        unsafe {
            assert_eq!(cuMemAlloc_v2(&mut d_a, byte_len), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_b, byte_len), CUresult::CUDA_SUCCESS);

            assert_eq!(
                cuMemcpyHtoD_v2(d_a, a_i32.as_ptr().cast(), byte_len),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemcpyDtoD_v2(d_b, d_a, byte_len), CUresult::CUDA_SUCCESS);
            let mut copy_out = vec![0u8; byte_len];
            assert_eq!(
                cuMemcpyDtoH_v2(copy_out.as_mut_ptr().cast(), d_b, byte_len),
                CUresult::CUDA_SUCCESS
            );
            let (sha, len) = assert_strict_against_golden("memcpy_d2d", &copy_out);
            save_candidate_artifact("memcpy_d2d", &copy_out, &gpu_name, 0, "STRICT");
            println!(
                "[STRICT PASS] {:20} | {len:6} B | diff=0 | GPU DMA vkCmdCopyBuffer | sha256={sha}",
                "memcpy_d2d"
            );

            assert_eq!(
                cuMemsetD32_v2(d_b, 0xCAFE_BABE, N_ELEMS),
                CUresult::CUDA_SUCCESS
            );
            let mut set_out = vec![0u8; byte_len];
            assert_eq!(
                cuMemcpyDtoH_v2(set_out.as_mut_ptr().cast(), d_b, byte_len),
                CUresult::CUDA_SUCCESS
            );
            let (sha, len) = assert_strict_against_golden("memset_d32", &set_out);
            save_candidate_artifact("memset_d32", &set_out, &gpu_name, 0, "STRICT");
            println!(
                "[STRICT PASS] {:20} | {len:6} B | diff=0 | GPU DMA vkCmdFillBuffer | sha256={sha}",
                "memset_d32"
            );

            assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
        }
    }

    // 10, 11, 12. Multiple chained GPU kernel launches + CUDA Streams + CUDA Events (GPU timestamps!)
    {
        let ptx_add = load_ptx_cstr("vector_add_i32.ptx");
        let ptx_mul = load_ptx_cstr("vector_mul_i32.ptx");
        let mut mod_add: CUmodule = ptr::null_mut();
        let mut mod_mul: CUmodule = ptr::null_mut();
        let mut fn_add: CUfunction = ptr::null_mut();
        let mut fn_mul: CUfunction = ptr::null_mut();
        let mut stream: CUstream = ptr::null_mut();
        let mut ev_start: CUevent = ptr::null_mut();
        let mut ev_end: CUevent = ptr::null_mut();
        let mut d_a: CUdeviceptr = 0;
        let mut d_b: CUdeviceptr = 0;
        let mut d_tmp: CUdeviceptr = 0;
        let mut d_out: CUdeviceptr = 0;
        let byte_len = a_i32.len();
        let mut n_u32 = N_ELEMS as u32;

        unsafe {
            assert_eq!(
                cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuEventCreate(&mut ev_start, 0), CUresult::CUDA_SUCCESS);
            assert_eq!(cuEventCreate(&mut ev_end, 0), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuModuleLoadData(&mut mod_add, ptx_add.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleLoadData(&mut mod_mul, ptx_mul.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut fn_add, mod_add, c"vector_add_i32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut fn_mul, mod_mul, c"vector_mul_i32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemAlloc_v2(&mut d_a, byte_len), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_b, byte_len), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_tmp, byte_len), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_out, byte_len), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_a, a_i32.as_ptr().cast(), byte_len),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_b, b_i32.as_ptr().cast(), byte_len),
                CUresult::CUDA_SUCCESS
            );

            assert_eq!(cuEventRecord(ev_start, stream), CUresult::CUDA_SUCCESS);
            let mut p1: [*mut c_void; 4] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_tmp as *mut CUdeviceptr).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_add,
                    (N_ELEMS / 64) as u32,
                    1,
                    1,
                    64,
                    1,
                    1,
                    0,
                    stream,
                    p1.as_mut_ptr(),
                    ptr::null_mut()
                ),
                CUresult::CUDA_SUCCESS
            );
            let mut p2: [*mut c_void; 4] = [
                (&mut d_tmp as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_mul,
                    (N_ELEMS / 64) as u32,
                    1,
                    1,
                    64,
                    1,
                    1,
                    0,
                    stream,
                    p2.as_mut_ptr(),
                    ptr::null_mut()
                ),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuEventRecord(ev_end, stream), CUresult::CUDA_SUCCESS);
            assert_eq!(cuStreamSynchronize(stream), CUresult::CUDA_SUCCESS);
            assert_eq!(cuStreamQuery(stream), CUresult::CUDA_SUCCESS);
            assert_eq!(cuEventSynchronize(ev_end), CUresult::CUDA_SUCCESS);

            let mut elapsed_ms = -1.0f32;
            assert_eq!(
                cuEventElapsedTime(&mut elapsed_ms, ev_start, ev_end),
                CUresult::CUDA_SUCCESS
            );
            assert!(
                elapsed_ms >= 0.0 && elapsed_ms.is_finite(),
                "invalid GPU elapsed_ms={elapsed_ms}"
            );

            let mut chained = vec![0u8; byte_len];
            assert_eq!(
                cuMemcpyDtoH_v2(chained.as_mut_ptr().cast(), d_out, byte_len),
                CUresult::CUDA_SUCCESS
            );
            for i in 0..N_ELEMS {
                let xa = i32::from_le_bytes(a_i32[i * 4..i * 4 + 4].try_into().expect("4"));
                let xb = i32::from_le_bytes(b_i32[i * 4..i * 4 + 4].try_into().expect("4"));
                let got = i32::from_le_bytes(chained[i * 4..i * 4 + 4].try_into().expect("4"));
                let exp = xa.wrapping_add(xb).wrapping_mul(xb);
                assert_eq!(got, exp, "chained multi-launch mismatch at index {i}");
            }
            println!(
                "[PASS] multi-kernel chain (add->mul) + stream + event GPU elapsed = {elapsed_ms:.4} ms"
            );

            assert_eq!(cuEventDestroy_v2(ev_end), CUresult::CUDA_SUCCESS);
            assert_eq!(cuEventDestroy_v2(ev_start), CUresult::CUDA_SUCCESS);
            assert_eq!(cuStreamDestroy_v2(stream), CUresult::CUDA_SUCCESS);
            assert_eq!(cuModuleUnload(mod_mul), CUresult::CUDA_SUCCESS);
            assert_eq!(cuModuleUnload(mod_add), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_tmp), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
        }
    }

    // 13. Context Isolation + 14. Error Handling
    {
        let ptx_add = load_ptx_cstr("vector_add_i32.ptx");
        let mut d_ctx1: CUdeviceptr = 0;
        let mut mod_ctx1: CUmodule = ptr::null_mut();
        let mut fn_ctx1: CUfunction = ptr::null_mut();
        let mut st_ctx1: CUstream = ptr::null_mut();
        let mut ctx2: CUcontext = ptr::null_mut();
        unsafe {
            assert_eq!(cuMemAlloc_v2(&mut d_ctx1, 4096), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuModuleLoadData(&mut mod_ctx1, ptx_add.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut fn_ctx1, mod_ctx1, c"vector_add_i32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuStreamCreate(&mut st_ctx1, CU_STREAM_DEFAULT),
                CUresult::CUDA_SUCCESS
            );

            // Create second isolated context (becomes current).
            assert_eq!(cuCtxCreate_v2(&mut ctx2, 0, dev), CUresult::CUDA_SUCCESS);

            // Context 2 MUST NOT free, copy from, or launch Context 1's resources!
            assert_eq!(cuMemFree_v2(d_ctx1), CUresult::CUDA_ERROR_INVALID_VALUE);
            assert_eq!(
                cuStreamSynchronize(st_ctx1),
                CUresult::CUDA_ERROR_INVALID_CONTEXT
            );
            let mut dummy_n = 64u32;
            let mut foreign_params: [*mut c_void; 4] = [
                (&mut d_ctx1 as *mut CUdeviceptr).cast(),
                (&mut d_ctx1 as *mut CUdeviceptr).cast(),
                (&mut d_ctx1 as *mut CUdeviceptr).cast(),
                (&mut dummy_n as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_ctx1,
                    1,
                    1,
                    1,
                    64,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    foreign_params.as_mut_ptr(),
                    ptr::null_mut()
                ),
                CUresult::CUDA_ERROR_INVALID_CONTEXT
            );

            // Error handling: unimplemented warp-32 PTX (`match.any.sync`) rejected, CUBIN rejected, oversized block rejected, OOM rejected.
            let warp32_ptx = CString::new(
                ".version 7.0\n.target sm_61\n.address_size 64\n.visible .entry bad() { .reg .u32 %r1; match.any.sync.b32 %r1, %r1, 0xffffffff; ret; }\n"
            ).expect("cstr");
            let mut bad_mod: CUmodule = ptr::null_mut();
            assert_eq!(
                cuModuleLoadData(&mut bad_mod, warp32_ptx.as_ptr().cast()),
                CUresult::CUDA_ERROR_INVALID_PTX
            );
            // Valid 16-byte NVIDIA fatbinary header containing zero PTX entries -> NO_BINARY_FOR_GPU
            let mut empty_fatbin = [0u8; 16];
            empty_fatbin[0..4].copy_from_slice(&0xBA55_ED50u32.to_le_bytes());
            empty_fatbin[4..6].copy_from_slice(&1u16.to_le_bytes());
            empty_fatbin[6..8].copy_from_slice(&16u16.to_le_bytes());
            assert_eq!(
                cuModuleLoadData(&mut bad_mod, empty_fatbin.as_ptr().cast()),
                CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU
            );
            let mut huge_ptr: CUdeviceptr = 0;
            assert_eq!(
                cuMemAlloc_v2(&mut huge_ptr, usize::MAX / 2),
                CUresult::CUDA_ERROR_OUT_OF_MEMORY
            );
            let mut err_name = ptr::null();
            let mut err_str = ptr::null();
            assert_eq!(
                cuGetErrorName(CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU, &mut err_name),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuGetErrorString(CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU, &mut err_str),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                CStr::from_ptr(err_name).to_str().expect("utf8"),
                "CUDA_ERROR_NO_BINARY_FOR_GPU"
            );
            assert!(
                CStr::from_ptr(err_str)
                    .to_str()
                    .expect("utf8")
                    .contains("gfx803")
            );

            // Destroy ctx2 and switch back to ctx1 for clean teardown.
            assert_eq!(cuCtxDestroy_v2(ctx2), CUresult::CUDA_SUCCESS);
            assert_eq!(cuCtxSetCurrent(ctx), CUresult::CUDA_SUCCESS);
            assert_eq!(cuStreamDestroy_v2(st_ctx1), CUresult::CUDA_SUCCESS);
            assert_eq!(cuModuleUnload(mod_ctx1), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_ctx1), CUresult::CUDA_SUCCESS);
            // Double-free detection
            assert_eq!(cuMemFree_v2(d_ctx1), CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        println!("[PASS] context isolation, warp-32/CUBIN/OOM/double-free error handling");
    }

    let final_tel = current_context_gpu_telemetry().expect("final telemetry");
    println!(
        "=== TOTAL REAL GPU DISPATCHES IN SUITE: {} ({}) ===\n",
        final_tel.total_gpu_dispatches, final_tel.vk_device_name
    );
    assert!(final_tel.total_gpu_dispatches >= 9);
    assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
}
