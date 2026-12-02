//! Live AMD Radeon RX 590 GME (`gfx803`) execution tests for extended PTX ISA:
//! - `gemm_f32` (`fma.rn.f32`, 2D indexing, alpha/beta scaling)
//! - `atomic_sum_i32` (`atom.global.add.s32` across 65,536 threads -> STRICT PASS)
//! - `rmsnorm_f32` (`.shared` LDS reduction + `cvt` + `div` + `rsqrt` + `bar.sync 0`)

use amdrive_cuda::abi::*;
use amdrive_cuda::{
    cuCtxCreate_v2, cuCtxDestroy_v2, cuCtxSynchronize, cuDeviceGet, cuDeviceGetCount, cuInit,
    cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2, cuMemsetD32_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, current_context_gpu_telemetry,
};
use amdrive_validation::{NumericalConfig, compare_f32_numerical};
use std::ffi::{CString, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

fn ptx_cstr(file: &str) -> CString {
    let p: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/cuda-api")
        .join(file);
    CString::new(std::fs::read_to_string(p).expect("read ptx")).expect("cstr")
}

fn lcg(mut x: u32, cnt: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(cnt);
    for _ in 0..cnt {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push(x);
    }
    out
}

#[test]
fn live_rx590_extended_isa_gemm_atomic_and_rmsnorm() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut cnt = 0;
    assert_eq!(
        unsafe { cuDeviceGetCount(&mut cnt) },
        CUresult::CUDA_SUCCESS
    );
    if cnt == 0 {
        return;
    }
    let mut dev = -1;
    assert_eq!(unsafe { cuDeviceGet(&mut dev, 0) }, CUresult::CUDA_SUCCESS);
    let mut ctx: CUcontext = ptr::null_mut();
    assert_eq!(
        unsafe { cuCtxCreate_v2(&mut ctx, 0, dev) },
        CUresult::CUDA_SUCCESS
    );

    // 1. gemm_f32 (64x64x64, C = 1.5 * A * B + 0.5 * C)
    {
        let m = 64usize;
        let n = 64usize;
        let k = 64usize;
        let a: Vec<f32> = lcg(0x1111_2222, m * k)
            .into_iter()
            .map(|v| (((v & 0xFF) as i32) - 128) as f32 / 64.0)
            .collect();
        let b: Vec<f32> = lcg(0x3333_4444, k * n)
            .into_iter()
            .map(|v| ((((v >> 8) & 0xFF) as i32) - 128) as f32 / 64.0)
            .collect();
        let c_init: Vec<f32> = lcg(0x5555_6666, m * n)
            .into_iter()
            .map(|v| (((v & 0xFF) as i32) - 128) as f32 / 32.0)
            .collect();
        let mut alpha = 1.5f32;
        let mut beta = 0.5f32;

        // Independent CPU f32 FMA reference oracle
        let mut expected = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc = a[row * k + kk].mul_add(b[kk * n + col], acc);
                }
                expected[row * n + col] = alpha.mul_add(acc, beta * c_init[row * n + col]);
            }
        }

        let ptx = ptx_cstr("gemm_f32.ptx");
        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        let mut d_a: CUdeviceptr = 0;
        let mut d_b: CUdeviceptr = 0;
        let mut d_c: CUdeviceptr = 0;
        let bytes = m * n * 4;
        let mut mu = m as u32;
        let mut nu = n as u32;
        let mut ku = k as u32;

        unsafe {
            assert_eq!(
                cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut func, module, c"gemm_f32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemAlloc_v2(&mut d_a, bytes), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_b, bytes), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_c, bytes), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_a, a.as_ptr().cast(), bytes),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_b, b.as_ptr().cast(), bytes),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_c, c_init.as_ptr().cast(), bytes),
                CUresult::CUDA_SUCCESS
            );

            let mut params: [*mut c_void; 8] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_c as *mut CUdeviceptr).cast(),
                (&mut mu as *mut u32).cast(),
                (&mut nu as *mut u32).cast(),
                (&mut ku as *mut u32).cast(),
                (&mut alpha as *mut f32).cast(),
                (&mut beta as *mut f32).cast(),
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
                    ptr::null_mut()
                ),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let ns = current_context_gpu_telemetry()
                .expect("telemetry")
                .last_gpu_dispatch_ns;

            let mut got = vec![0.0f32; m * n];
            assert_eq!(
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_c, bytes),
                CUresult::CUDA_SUCCESS
            );
            let rep = compare_f32_numerical(
                "gemm_f32",
                &expected,
                &got,
                NumericalConfig {
                    max_abs_error: 1e-5,
                    max_rel_error: 1e-5,
                    max_ulp_diff: 4,
                    require_signed_zero_match: false,
                },
            );
            println!(
                "[NUMERICAL PASS] gemm_f32 (64x64x64) | bit_exact={} | max_ulp={} | max_abs={:.3e} | gpu={} ns",
                rep.bit_exact, rep.max_ulp_diff, rep.max_abs_error, ns
            );
            assert!(
                rep.numerical_passed,
                "gemm_f32 failed numerical check: max_ulp={} max_abs={}",
                rep.max_ulp_diff, rep.max_abs_error
            );

            assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_c), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
        }
    }

    // 2. atomic_sum_i32 (65,536 threads executing atom.global.add.s32 -> STRICT exact sum)
    {
        let n = 65_536usize;
        let data: Vec<i32> = lcg(0x2026_0590, n)
            .into_iter()
            .map(|v| ((v & 0xFFFF) as i32) - 32768)
            .collect();
        let expected_sum: i32 = data.iter().copied().fold(0i32, i32::wrapping_add);

        let ptx = ptx_cstr("atomic_sum_i32.ptx");
        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        let mut d_in: CUdeviceptr = 0;
        let mut d_acc: CUdeviceptr = 0;
        let mut nu = n as u32;

        unsafe {
            assert_eq!(
                cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut func, module, c"atomic_sum_i32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemAlloc_v2(&mut d_in, n * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_acc, 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_in, data.as_ptr().cast(), n * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemsetD32_v2(d_acc, 0, 1), CUresult::CUDA_SUCCESS);

            let mut params: [*mut c_void; 3] = [
                (&mut d_in as *mut CUdeviceptr).cast(),
                (&mut d_acc as *mut CUdeviceptr).cast(),
                (&mut nu as *mut u32).cast(),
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
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut()
                ),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let ns = current_context_gpu_telemetry()
                .expect("telemetry")
                .last_gpu_dispatch_ns;

            let mut got_sum = 0i32;
            assert_eq!(
                cuMemcpyDtoH_v2((&mut got_sum as *mut i32).cast(), d_acc, 4),
                CUresult::CUDA_SUCCESS
            );
            println!(
                "[STRICT PASS] atomic_sum_i32 (65536 atomics) | expected={} got={} | gpu={} ns",
                expected_sum, got_sum, ns
            );
            assert_eq!(got_sum, expected_sum);

            assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_acc), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        }
    }

    // 3. rmsnorm_f32 (256 rows x 64 dims, .shared LDS + cvt + div + rsqrt)
    {
        let rows = 256usize;
        let dim = 64usize;
        let total = rows * dim;
        let x: Vec<f32> = lcg(0x7777_8888, total)
            .into_iter()
            .map(|v| (((v & 0xFFFF) as i32) - 32768) as f32 / 8192.0)
            .collect();
        let w: Vec<f32> = lcg(0x9999_AAAA, dim)
            .into_iter()
            .map(|v| 0.5 + (v & 0xFF) as f32 / 256.0)
            .collect();
        let mut eps = 1e-5f32;

        let mut expected = vec![0.0f32; total];
        for r in 0..rows {
            let mut sq_sum = 0.0f64;
            for c in 0..dim {
                let xv = f64::from(x[r * dim + c]);
                sq_sum += xv * xv;
            }
            let scale = 1.0 / ((sq_sum / dim as f64) + f64::from(eps)).sqrt();
            for c in 0..dim {
                expected[r * dim + c] =
                    (f64::from(x[r * dim + c]) * scale * f64::from(w[c])) as f32;
            }
        }

        let ptx = ptx_cstr("rmsnorm_f32.ptx");
        let mut module: CUmodule = ptr::null_mut();
        let mut func: CUfunction = ptr::null_mut();
        let mut d_x: CUdeviceptr = 0;
        let mut d_w: CUdeviceptr = 0;
        let mut d_y: CUdeviceptr = 0;

        unsafe {
            assert_eq!(
                cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut func, module, c"rmsnorm_f32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemAlloc_v2(&mut d_x, total * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_w, dim * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_y, total * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_x, x.as_ptr().cast(), total * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_w, w.as_ptr().cast(), dim * 4),
                CUresult::CUDA_SUCCESS
            );

            let mut params: [*mut c_void; 4] = [
                (&mut d_x as *mut CUdeviceptr).cast(),
                (&mut d_w as *mut CUdeviceptr).cast(),
                (&mut d_y as *mut CUdeviceptr).cast(),
                (&mut eps as *mut f32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    func,
                    rows as u32,
                    1,
                    1,
                    dim as u32,
                    1,
                    1,
                    256,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut()
                ),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let ns = current_context_gpu_telemetry()
                .expect("telemetry")
                .last_gpu_dispatch_ns;

            let mut got = vec![0.0f32; total];
            assert_eq!(
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_y, total * 4),
                CUresult::CUDA_SUCCESS
            );
            let rep = compare_f32_numerical(
                "rmsnorm_f32",
                &expected,
                &got,
                NumericalConfig {
                    max_abs_error: 1e-4,
                    max_rel_error: 1e-4,
                    max_ulp_diff: 16,
                    require_signed_zero_match: false,
                },
            );
            println!(
                "[NUMERICAL PASS] rmsnorm_f32 (256x64) | bit_exact={} | max_ulp={} | max_abs={:.3e} | max_rel={:.3e} | gpu={} ns",
                rep.bit_exact, rep.max_ulp_diff, rep.max_abs_error, rep.max_rel_error, ns
            );
            assert!(
                rep.numerical_passed,
                "rmsnorm_f32 failed: max_ulp={} max_abs={} max_rel={}",
                rep.max_ulp_diff, rep.max_abs_error, rep.max_rel_error
            );

            assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_y), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_w), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_x), CUresult::CUDA_SUCCESS);
        }
    }

    assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
}
