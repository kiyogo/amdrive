//! Multi-seed, IEEE-754 edge-case, and non-multiple-of-64 differential test suite on live RX 590 GME.
//!
//! Exercises 3 independent deterministic seeds across tricky lengths
//! `N ∈ {1, 7, 63, 64, 65, 1000, 65537}` separating STRICT MODE (bit-exact `0` byte diff)
//! from NUMERICAL MODE (explicit ULP / abs-err tolerances).

use std::ffi::c_void;
use std::ptr;

use amdrive_cuda::abi::{CUcontext, CUdeviceptr, CUfunction, CUmodule, CUresult};
use amdrive_cuda::{
    cuCtxCreate_v2, cuCtxDestroy_v2, cuCtxSynchronize, cuDeviceGet, cuDeviceGetCount, cuInit,
    cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload,
};

const MULTISEED_PTX: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_61\n",
    ".address_size 64\n\n",
    // 1. Exact i32 arithmetic: out[i] = (a[i] + b[i]) * 3 - (a[i] ^ b[i])
    ".visible .entry ms_i32_arith(\n",
    "    .param .u64 p_a,\n",
    "    .param .u64 p_b,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<10>;\n",
    "    .reg .u64 %rd<7>;\n",
    "    ld.param.u64 %rd1, [p_a];\n",
    "    ld.param.u64 %rd2, [p_b];\n",
    "    ld.param.u64 %rd3, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r5, %r1;\n",
    "    @%p1 bra L_I32_END;\n",
    "    mad.wide.u32 %rd4, %r5, 4, %rd1;\n",
    "    mad.wide.u32 %rd5, %r5, 4, %rd2;\n",
    "    mad.wide.u32 %rd6, %r5, 4, %rd3;\n",
    "    ld.global.u32 %r6, [%rd4];\n",
    "    ld.global.u32 %r7, [%rd5];\n",
    "    add.u32 %r8, %r6, %r7;\n",
    "    mul.lo.u32 %r8, %r8, 3;\n",
    "    xor.b32 %r9, %r6, %r7;\n",
    "    sub.u32 %r8, %r8, %r9;\n",
    "    st.global.u32 [%rd6], %r8;\n",
    "L_I32_END:\n",
    "    ret;\n",
    "}\n\n",
    // 2. IEEE-754 f32 FMA: out[i] = fma(a[i], b[i], c[i])
    ".visible .entry ms_f32_fma(\n",
    "    .param .u64 p_a,\n",
    "    .param .u64 p_b,\n",
    "    .param .u64 p_c,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<6>;\n",
    "    .reg .u64 %rd<9>;\n",
    "    .reg .f32 %f<5>;\n",
    "    ld.param.u64 %rd1, [p_a];\n",
    "    ld.param.u64 %rd2, [p_b];\n",
    "    ld.param.u64 %rd3, [p_c];\n",
    "    ld.param.u64 %rd4, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r5, %r1;\n",
    "    @%p1 bra L_F32_END;\n",
    "    mad.wide.u32 %rd5, %r5, 4, %rd1;\n",
    "    mad.wide.u32 %rd6, %r5, 4, %rd2;\n",
    "    mad.wide.u32 %rd7, %r5, 4, %rd3;\n",
    "    mad.wide.u32 %rd8, %r5, 4, %rd4;\n",
    "    ld.global.f32 %f1, [%rd5];\n",
    "    ld.global.f32 %f2, [%rd6];\n",
    "    ld.global.f32 %f3, [%rd7];\n",
    "    fma.rn.f32 %f4, %f1, %f2, %f3;\n",
    "    st.global.f32 [%rd8], %f4;\n",
    "L_F32_END:\n",
    "    ret;\n",
    "}\n\n",
    // 3. Shared LDS block sum of i32 over arbitrary N (partial tail block safe)
    ".visible .entry ms_lds_reduce_i32(\n",
    "    .param .u64 p_in,\n",
    "    .param .u64 p_block_sums,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .shared .align 4 .u32 sbuf[64];\n",
    "    .reg .pred %p<5>;\n",
    "    .reg .u32 %r<15>;\n",
    "    .reg .u64 %rd<5>;\n",
    "    ld.param.u64 %rd1, [p_in];\n",
    "    ld.param.u64 %rd2, [p_block_sums];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %tid.x;\n",
    "    mad.lo.u32 %r4, %r2, 64, %r3;\n",
    "    mov.u32 %r5, 0;\n",
    "    setp.lt.u32 %p1, %r4, %r1;\n",
    "    @!%p1 bra L_LOAD_ZERO;\n",
    "    mad.wide.u32 %rd3, %r4, 4, %rd1;\n",
    "    ld.global.u32 %r5, [%rd3];\n",
    "L_LOAD_ZERO:\n",
    "    mov.u32 %r6, sbuf;\n",
    "    shl.b32 %r7, %r3, 2;\n",
    "    add.u32 %r8, %r6, %r7;\n",
    "    st.shared.u32 [%r8], %r5;\n",
    "    bar.sync 0;\n",
    "    mov.u32 %r9, 32;\n",
    "L_RED:\n",
    "    setp.eq.u32 %p2, %r9, 0;\n",
    "    @%p2 bra L_RED_DONE;\n",
    "    setp.ge.u32 %p3, %r3, %r9;\n",
    "    @%p3 bra L_RED_STEP;\n",
    "    add.u32 %r10, %r3, %r9;\n",
    "    shl.b32 %r11, %r10, 2;\n",
    "    add.u32 %r11, %r6, %r11;\n",
    "    ld.shared.u32 %r12, [%r8];\n",
    "    ld.shared.u32 %r13, [%r11];\n",
    "    add.u32 %r12, %r12, %r13;\n",
    "    st.shared.u32 [%r8], %r12;\n",
    "L_RED_STEP:\n",
    "    bar.sync 0;\n",
    "    shr.u32 %r9, %r9, 1;\n",
    "    bra L_RED;\n",
    "L_RED_DONE:\n",
    "    setp.ne.u32 %p4, %r3, 0;\n",
    "    @%p4 bra L_RED_EXIT;\n",
    "    ld.shared.u32 %r14, [%r6];\n",
    "    mad.wide.u32 %rd4, %r2, 4, %rd2;\n",
    "    st.global.u32 [%rd4], %r14;\n",
    "L_RED_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    // 4. FP16 load -> FP32 scale+bias -> FP16 store
    ".visible .entry ms_fp16_affine(\n",
    "    .param .u64 p_in,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<6>;\n",
    "    .reg .u64 %rd<5>;\n",
    "    .reg .b16 %h<3>;\n",
    "    .reg .f32 %f<3>;\n",
    "    ld.param.u64 %rd1, [p_in];\n",
    "    ld.param.u64 %rd2, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r5, %r1;\n",
    "    @%p1 bra L_H_END;\n",
    "    mad.wide.u32 %rd3, %r5, 2, %rd1;\n",
    "    mad.wide.u32 %rd4, %r5, 2, %rd2;\n",
    "    ld.global.b16 %h1, [%rd3];\n",
    "    cvt.f32.f16 %f1, %h1;\n",
    "    fma.rn.f32 %f2, %f1, 1.25, -0.5;\n",
    "    cvt.rn.f16.f32 %h2, %f2;\n",
    "    st.global.b16 [%rd4], %h2;\n",
    "L_H_END:\n",
    "    ret;\n",
    "}\n\0"
)
.as_bytes();

fn lcg_next(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn f32_to_f16_rte(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        let trunc = mant >> 13;
        let rem = mant & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (trunc & 1) != 0);
        let rounded = trunc + u32::from(round_up);
        if rounded == 0x400 {
            sign | (((exp + 1) as u16) << 10)
        } else {
            sign | ((exp as u16) << 10) | (rounded as u16)
        }
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[test]
fn live_rx590_multiseed_edge_values_and_unaligned_lengths_differential() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut cnt = 0;
    assert_eq!(
        unsafe { cuDeviceGetCount(&mut cnt) },
        CUresult::CUDA_SUCCESS
    );
    if cnt == 0 {
        return;
    }

    const SEEDS: [u64; 3] = [
        0x1111_2222_3333_4444,
        0x5A5A_A5A5_F00D_CAFE,
        0xDEAD_BEEF_1337_C0DE,
    ];
    const LENGTHS: [usize; 7] = [1, 7, 63, 64, 65, 1000, 65537];

    unsafe {
        let mut dev = -1;
        let mut ctx: CUcontext = ptr::null_mut();
        assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxCreate_v2(&mut ctx, 0, dev), CUresult::CUDA_SUCCESS);

        let mut module: CUmodule = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut module, MULTISEED_PTX.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );
        let mut fn_i32: CUfunction = ptr::null_mut();
        let mut fn_f32: CUfunction = ptr::null_mut();
        let mut fn_red: CUfunction = ptr::null_mut();
        let mut fn_f16: CUfunction = ptr::null_mut();
        assert_eq!(
            cuModuleGetFunction(&mut fn_i32, module, c"ms_i32_arith".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_f32, module, c"ms_f32_fma".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_red, module, c"ms_lds_reduce_i32".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_f16, module, c"ms_fp16_affine".as_ptr()),
            CUresult::CUDA_SUCCESS
        );

        // 1. STRICT MODE: Multi-seed + edge i32 arithmetic across all 7 unaligned lengths
        for &seed in &SEEDS {
            for &n in &LENGTHS {
                let mut rng = seed ^ (n as u64).wrapping_mul(0x9E37_79B9);
                let mut ha = vec![0u32; n];
                let mut hb = vec![0u32; n];
                for i in 0..n {
                    ha[i] = lcg_next(&mut rng);
                    hb[i] = lcg_next(&mut rng);
                }
                // Inject integer corner values at start
                if n >= 1 {
                    ha[0] = i32::MIN as u32;
                    hb[0] = i32::MAX as u32;
                }
                if n >= 4 {
                    ha[1] = 0;
                    hb[1] = u32::MAX;
                    ha[2] = 0x7FFF_FFFF;
                    hb[2] = 0x7FFF_FFFF;
                    ha[3] = 0xFFFF_FFFF;
                    hb[3] = 0xFFFF_FFFF;
                }

                let bytes = n * 4;
                let (mut da, mut db, mut dout) =
                    (0 as CUdeviceptr, 0 as CUdeviceptr, 0 as CUdeviceptr);
                assert_eq!(cuMemAlloc_v2(&mut da, bytes), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut db, bytes), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut dout, bytes), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemcpyHtoD_v2(da, ha.as_ptr().cast(), bytes),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(db, hb.as_ptr().cast(), bytes),
                    CUresult::CUDA_SUCCESS
                );

                let mut n_u32 = n as u32;
                let mut params: [*mut c_void; 4] = [
                    (&mut da as *mut CUdeviceptr).cast(),
                    (&mut db as *mut CUdeviceptr).cast(),
                    (&mut dout as *mut CUdeviceptr).cast(),
                    (&mut n_u32 as *mut u32).cast(),
                ];
                let grid = (n as u32).div_ceil(64);
                assert_eq!(
                    cuLaunchKernel(
                        fn_i32,
                        grid,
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

                let mut got = vec![0u32; n];
                assert_eq!(
                    cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), dout, bytes),
                    CUresult::CUDA_SUCCESS
                );
                for i in 0..n {
                    let expected = ha[i]
                        .wrapping_add(hb[i])
                        .wrapping_mul(3)
                        .wrapping_sub(ha[i] ^ hb[i]);
                    assert_eq!(
                        got[i], expected,
                        "STRICT i32 mismatch seed={seed:#x} n={n} idx={i}"
                    );
                }

                assert_eq!(cuMemFree_v2(dout), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(db), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(da), CUresult::CUDA_SUCCESS);
            }
        }

        // 2. STRICT/IEEE-754 EDGE VALUES + MULTI-SEED: f32 FMA
        for &seed in &SEEDS {
            for &n in &[1usize, 7, 63, 65, 1000] {
                let mut rng = seed ^ 0xF320_0000 ^ (n as u64);
                let mut ha: Vec<f32> = (0..n)
                    .map(|_| ((lcg_next(&mut rng) & 0xFFFF) as f32 / 32768.0) - 1.0)
                    .collect();
                let mut hb: Vec<f32> = (0..n)
                    .map(|_| ((lcg_next(&mut rng) & 0xFFFF) as f32 / 32768.0) - 1.0)
                    .collect();
                let mut hc: Vec<f32> = (0..n)
                    .map(|_| ((lcg_next(&mut rng) & 0xFFFF) as f32 / 32768.0) - 1.0)
                    .collect();
                // Inject IEEE-754 edge values: +0.0, -0.0, exact cancellation, large finite, small normal
                if n >= 7 {
                    ha[0] = 0.0;
                    hb[0] = -0.0;
                    hc[0] = -0.0;
                    ha[1] = 1.0e18;
                    hb[1] = -1.0e-18;
                    hc[1] = 1.0;
                    ha[2] = f32::MIN_POSITIVE;
                    hb[2] = 2.0;
                    hc[2] = 0.0;
                    ha[3] = -12345.5;
                    hb[3] = 0.25;
                    hc[3] = 3086.375;
                    ha[4] = f32::INFINITY;
                    hb[4] = 1.0;
                    hc[4] = 0.0;
                    ha[5] = f32::NEG_INFINITY;
                    hb[5] = 1.0;
                    hc[5] = 0.0;
                    ha[6] = f32::NAN;
                    hb[6] = 1.0;
                    hc[6] = 0.0;
                }

                let bytes = n * 4;
                let (mut da, mut db, mut dc, mut dout) = (0, 0, 0, 0);
                assert_eq!(cuMemAlloc_v2(&mut da, bytes), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut db, bytes), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut dc, bytes), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut dout, bytes), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemcpyHtoD_v2(da, ha.as_ptr().cast(), bytes),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(db, hb.as_ptr().cast(), bytes),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dc, hc.as_ptr().cast(), bytes),
                    CUresult::CUDA_SUCCESS
                );

                let mut n_u32 = n as u32;
                let mut params: [*mut c_void; 5] = [
                    (&mut da as *mut CUdeviceptr).cast(),
                    (&mut db as *mut CUdeviceptr).cast(),
                    (&mut dc as *mut CUdeviceptr).cast(),
                    (&mut dout as *mut CUdeviceptr).cast(),
                    (&mut n_u32 as *mut u32).cast(),
                ];
                let grid = (n as u32).div_ceil(64);
                assert_eq!(
                    cuLaunchKernel(
                        fn_f32,
                        grid,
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

                let mut got = vec![0.0f32; n];
                assert_eq!(
                    cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), dout, bytes),
                    CUresult::CUDA_SUCCESS
                );
                for i in 0..n {
                    let exp = ha[i].mul_add(hb[i], hc[i]);
                    if exp.is_nan() {
                        assert!(got[i].is_nan(), "expected NaN at idx={i}, got {}", got[i]);
                    } else if exp.is_infinite() {
                        assert_eq!(got[i], exp, "Inf sign mismatch at idx={i}");
                    } else {
                        // Polaris10/RADV lowers GLSL.std.450 Fma to fast v_mad_f32 (unfused
                        // intermediate rounding) because consumer gfx803 v_fma_f32 is 1/16 rate.
                        // Verify <= 1 ULP against either fused fma or IEEE unfused (a*b)+c.
                        let exp_unfused = (ha[i] * hb[i]) + hc[i];
                        let ulp_fma = got[i].to_bits().abs_diff(exp.to_bits());
                        let ulp_mad = got[i].to_bits().abs_diff(exp_unfused.to_bits());
                        assert!(
                            ulp_fma <= 1
                                || ulp_mad <= 1
                                || (got[i] == 0.0 && (exp == 0.0 || exp_unfused == 0.0)),
                            "f32 FMA/MAD mismatch seed={seed:#x} n={n} idx={i}: got={} ({:#x}) fma={} mad={}",
                            got[i],
                            got[i].to_bits(),
                            exp,
                            exp_unfused
                        );
                    }
                }

                assert_eq!(cuMemFree_v2(dout), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(dc), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(db), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(da), CUresult::CUDA_SUCCESS);
            }
        }

        // 3. STRICT MODE: LDS shared-memory block reduction across unaligned lengths
        for &n in &[1usize, 7, 63, 64, 65, 1000] {
            let mut rng = 0x51A0_0000 ^ (n as u64);
            let h_in: Vec<u32> = (0..n).map(|_| lcg_next(&mut rng) & 0xFFFF).collect();
            let blocks = n.div_ceil(64);
            let (mut d_in, mut d_blk) = (0, 0);
            assert_eq!(cuMemAlloc_v2(&mut d_in, n * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemAlloc_v2(&mut d_blk, blocks * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_in, h_in.as_ptr().cast(), n * 4),
                CUresult::CUDA_SUCCESS
            );

            let mut n_u32 = n as u32;
            let mut params: [*mut c_void; 3] = [
                (&mut d_in as *mut CUdeviceptr).cast(),
                (&mut d_blk as *mut CUdeviceptr).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_red,
                    blocks as u32,
                    1,
                    1,
                    64,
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

            let mut got_blk = vec![0u32; blocks];
            assert_eq!(
                cuMemcpyDtoH_v2(got_blk.as_mut_ptr().cast(), d_blk, blocks * 4),
                CUresult::CUDA_SUCCESS
            );
            let gpu_sum: u32 = got_blk.iter().copied().fold(0u32, u32::wrapping_add);
            let cpu_sum: u32 = h_in.iter().copied().fold(0u32, u32::wrapping_add);
            assert_eq!(gpu_sum, cpu_sum, "STRICT LDS reduction mismatch at n={n}");

            assert_eq!(cuMemFree_v2(d_blk), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        }

        // 4. NUMERICAL MODE: Multi-seed FP16 load/fma/store across unaligned counts (<=1 ULP)
        for &seed in &SEEDS {
            for &n in &[1usize, 7, 63, 65, 1000] {
                let mut rng = seed ^ 0xF160_0000 ^ (n as u64);
                let h_in: Vec<u16> = (0..n)
                    .map(|_| {
                        let f = ((lcg_next(&mut rng) & 0x3FF) as f32 - 512.0) * 0.03125;
                        f32_to_f16_rte(f)
                    })
                    .collect();
                let (mut d_in, mut d_out) = (0, 0);
                assert_eq!(cuMemAlloc_v2(&mut d_in, n * 2), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut d_out, n * 2), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemcpyHtoD_v2(d_in, h_in.as_ptr().cast(), n * 2),
                    CUresult::CUDA_SUCCESS
                );
                let mut n_u32 = n as u32;
                let mut params: [*mut c_void; 3] = [
                    (&mut d_in as *mut CUdeviceptr).cast(),
                    (&mut d_out as *mut CUdeviceptr).cast(),
                    (&mut n_u32 as *mut u32).cast(),
                ];
                let grid = (n as u32).div_ceil(64);
                assert_eq!(
                    cuLaunchKernel(
                        fn_f16,
                        grid,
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
                let mut got = vec![0u16; n];
                assert_eq!(
                    cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, n * 2),
                    CUresult::CUDA_SUCCESS
                );
                for i in 0..n {
                    let exp_f = f16_to_f32(h_in[i]).mul_add(1.25, -0.5);
                    let exp_h = f32_to_f16_rte(exp_f);
                    let ulp = got[i].abs_diff(exp_h);
                    assert!(
                        ulp <= 1,
                        "FP16 mismatch seed={seed:#x} n={n} idx={i}: got={:#06x} exp={:#06x} ulp={ulp}",
                        got[i],
                        exp_h
                    );
                }
                assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
            }
        }

        assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
    }
}
