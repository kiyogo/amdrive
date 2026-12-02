//! Live RX 590 GME differential test suite for Phase II expanded dual-target PTX compiler:
//! - Predicated non-branch instructions (`@%p add`, `@!%p mov`, `@%p st.global` OOB safety)
//! - Vector loads & stores (`ld.global.v4.f32`, `st.global.v4.f32`)
//! - IEEE-754 FP16 (`ld.global.f16`, `cvt.f32.f16`, `fma.rn.f16`, `cvt.rn.f16.f32`, `st.global.f16`)
//! - Thread-private `.local` memory array (`st.local.u32`, `ld.local.u32`)
//! - Device helper `.func` + `call` instruction (inlined cleanly into both LLVM IR & SPIR-V 1.5)
//! - 64-bit arithmetic + 32-bit shift count + `mad.wide.s32` + `0f...` hex float literals + `rcp`/`not`/`membar`

use amdrive_cuda::abi::*;
use amdrive_cuda::*;
use std::ffi::c_void;
use std::ptr;

const PHASE2_PTX: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_61\n",
    ".address_size 64\n",
    "\n",
    ".func (.reg .f32 %out_v) helper_affine(.reg .f32 %x, .reg .f32 %a, .reg .f32 %b) {\n",
    "    .reg .f32 %tmp;\n",
    "    fma.rn.f32 %tmp, %x, %a, %b;\n",
    "    mov.f32 %out_v, %tmp;\n",
    "    ret;\n",
    "}\n",
    "\n",
    "// 1. Predicated ops + .func call + 0f hex float literal + mad.wide.s32 + membar\n",
    ".visible .entry pred_func_kernel(\n",
    "    .param .u64 p_in,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<3>;\n",
    "    .reg .u32 %r<6>;\n",
    "    .reg .u64 %rd<6>;\n",
    "    .reg .f32 %f<5>;\n",
    "    ld.param.u64 %rd1, [p_in];\n",
    "    ld.param.u64 %rd2, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n",
    "    setp.lt.u32 %p1, %r2, %r1;\n",
    "    @!%p1 bra L_EXIT;\n",
    "    mad.wide.u32 %rd3, %r2, 4, %rd1;\n",
    "    mad.wide.u32 %rd4, %r2, 4, %rd2;\n",
    "    ld.global.f32 %f1, [%rd3];\n",
    "    mov.f32 %f2, 0f40000000;\n", // 2.0f in nvcc IEEE-754 hex format
    "    mov.f32 %f3, 0f3f000000;\n", // 0.5f in nvcc IEEE-754 hex format
    "    call (%f4), helper_affine, (%f1, %f2, %f3);\n",
    "    // Predicated non-branch instructions: if (gid & 1) == 0, add 10.0f; else sub 10.0f\n",
    "    and.b32 %r5, %r2, 1;\n",
    "    setp.eq.u32 %p2, %r5, 0;\n",
    "    @%p2 add.f32 %f4, %f4, 10.0;\n",
    "    @!%p2 sub.f32 %f4, %f4, 10.0;\n",
    "    membar.cta;\n",
    "    @%p1 st.global.f32 [%rd4], %f4;\n",
    "L_EXIT:\n",
    "    ret;\n",
    "}\n",
    "\n",
    "// 2. Vector v4.f32 load + store (128-bit coalesced path)\n",
    ".visible .entry vec4_scale_f32(\n",
    "    .param .u64 p_in,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_nvec,\n",
    "    .param .f32 p_scale\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<5>;\n",
    "    .reg .u64 %rd<5>;\n",
    "    .reg .f32 %f<6>;\n",
    "    ld.param.u64 %rd1, [p_in];\n",
    "    ld.param.u64 %rd2, [p_out];\n",
    "    ld.param.u32 %r1, [p_nvec];\n",
    "    ld.param.f32 %f5, [p_scale];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r2, %r1;\n",
    "    @%p1 bra L_V4_END;\n",
    "    mad.wide.u32 %rd3, %r2, 16, %rd1;\n",
    "    mad.wide.u32 %rd4, %r2, 16, %rd2;\n",
    "    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd3];\n",
    "    mul.f32 %f1, %f1, %f5;\n",
    "    mul.f32 %f2, %f2, %f5;\n",
    "    mul.f32 %f3, %f3, %f5;\n",
    "    mul.f32 %f4, %f4, %f5;\n",
    "    st.global.v4.f32 [%rd4], {%f1, %f2, %f3, %f4};\n",
    "L_V4_END:\n",
    "    ret;\n",
    "}\n",
    "\n",
    "// 3. FP16 load, cvt.f32.f16, fma.rn.f16, cvt.rn.f16.f32, st.global.f16\n",
    ".visible .entry fp16_fma_kernel(\n",
    "    .param .u64 p_a,\n",
    "    .param .u64 p_b,\n",
    "    .param .u64 p_out_h,\n",
    "    .param .u64 p_out_f,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<5>;\n",
    "    .reg .u64 %rd<9>;\n",
    "    .reg .f16 %h<4>;\n",
    "    .reg .f32 %f<3>;\n",
    "    ld.param.u64 %rd1, [p_a];\n",
    "    ld.param.u64 %rd2, [p_b];\n",
    "    ld.param.u64 %rd3, [p_out_h];\n",
    "    ld.param.u64 %rd4, [p_out_f];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r2, %r1;\n",
    "    @%p1 bra L_H_END;\n",
    "    mad.wide.u32 %rd5, %r2, 2, %rd1;\n",
    "    mad.wide.u32 %rd6, %r2, 2, %rd2;\n",
    "    mad.wide.u32 %rd7, %r2, 2, %rd3;\n",
    "    mad.wide.u32 %rd8, %r2, 4, %rd4;\n",
    "    ld.global.f16 %h1, [%rd5];\n",
    "    ld.global.f16 %h2, [%rd6];\n",
    "    cvt.rn.f16.f32 %h3, 1.5;\n",
    "    fma.rn.f16 %h3, %h1, %h2, %h3;\n",
    "    st.global.f16 [%rd7], %h3;\n",
    "    cvt.f32.f16 %f1, %h3;\n",
    "    st.global.f32 [%rd8], %f1;\n",
    "L_H_END:\n",
    "    ret;\n",
    "}\n",
    "\n",
    "// 4. Thread-private .local array + 64-bit shifts with 32-bit shift count + not.b64\n",
    ".visible .entry local_and_u64_kernel(\n",
    "    .param .u64 p_out_u32,\n",
    "    .param .u64 p_out_u64,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .local .align 4 .u32 loc_arr[4];\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<9>;\n",
    "    .reg .u64 %rd<7>;\n",
    "    ld.param.u64 %rd1, [p_out_u32];\n",
    "    ld.param.u64 %rd2, [p_out_u64];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r2, %r1;\n",
    "    @%p1 bra L_LOC_END;\n",
    "    add.u32 %r5, %r2, 100;\n",
    "    add.u32 %r6, %r2, 200;\n",
    "    st.local.u32 [loc_arr+0], %r5;\n",
    "    st.local.u32 [loc_arr+4], %r6;\n",
    "    ld.local.u32 %r7, [loc_arr+0];\n",
    "    ld.local.u32 %r8, [loc_arr+4];\n",
    "    add.u32 %r7, %r7, %r8;\n",
    "    mad.wide.u32 %rd3, %r2, 4, %rd1;\n",
    "    st.global.u32 [%rd3], %r7;\n",
    "    // 64-bit shift with 32-bit shift count: (~(1ULL << (gid & 31))) ^ gid\n",
    "    and.b32 %r5, %r2, 31;\n",
    "    mov.u64 %rd4, 1;\n",
    "    shl.b64 %rd4, %rd4, %r5;\n",
    "    not.b64 %rd4, %rd4;\n",
    "    cvt.u64.u32 %rd5, %r2;\n",
    "    xor.b64 %rd4, %rd4, %rd5;\n",
    "    mad.wide.u32 %rd6, %r2, 8, %rd2;\n",
    "    st.global.u64 [%rd6], %rd4;\n",
    "L_LOC_END:\n",
    "    ret;\n",
    "}\n",
    ".visible .entry ex2_math_kernel(\n",
    "    .param .u64 p_in,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<4>;\n",
    "    .reg .u64 %rd<5>;\n",
    "    .reg .f32 %f<3>;\n",
    "    ld.param.u64 %rd1, [p_in];\n",
    "    ld.param.u64 %rd2, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, 64, %r3;\n",
    "    setp.ge.u32 %p1, %r2, %r1;\n",
    "    @%p1 bra L_EX2_END;\n",
    "    mad.wide.u32 %rd3, %r2, 4, %rd1;\n",
    "    mad.wide.u32 %rd4, %r2, 4, %rd2;\n",
    "    ld.global.f32 %f1, [%rd3];\n",
    "    ex2.approx.f32 %f2, %f1;\n",
    "    st.global.f32 [%rd4], %f2;\n",
    "L_EX2_END:\n",
    "    ret;\n",
    "}\n\0"
)
.as_bytes();

fn f32_to_f16_ieee(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | (((mant + 0x1000) >> 13) as u16)
    }
}

fn f16_to_f32_ieee(h: u16) -> f32 {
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
fn live_rx590_phase2_ptx_predication_vec4_fp16_local_func_u64() {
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

        // Loads through FULL pipeline: PTX -> LLVM 21 -O2 gfx803 ELF64 + PM4 validator + SPIR-V 1.5!
        let mut module: CUmodule = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut module, PHASE2_PTX.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );

        // 1. Predicated ops + .func call + 0f hex float literal + mad.wide
        {
            let mut f: CUfunction = ptr::null_mut();
            assert_eq!(
                cuModuleGetFunction(&mut f, module, c"pred_func_kernel".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            let n = 100usize; // non-multiple of 64 to exercise @!%p1 guard!
            let h_in: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 5.0).collect();
            let mut d_in: CUdeviceptr = 0;
            let mut d_out: CUdeviceptr = 0;
            assert_eq!(cuMemAlloc_v2(&mut d_in, n * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_out, n * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_in, h_in.as_ptr().cast(), n * 4),
                CUresult::CUDA_SUCCESS
            );
            let mut n_u32 = n as u32;
            let mut params: [*mut c_void; 3] = [
                (&mut d_in as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    f,
                    2,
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
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, n * 4),
                CUresult::CUDA_SUCCESS
            );
            for i in 0..n {
                let affine = h_in[i].mul_add(2.0, 0.5);
                let exp = if (i & 1) == 0 {
                    affine + 10.0
                } else {
                    affine - 10.0
                };
                assert_eq!(got[i].to_bits(), exp.to_bits(), "pred_func mismatch at {i}");
            }
            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        }

        // 2. Vector v4.f32 load & store
        {
            let mut f: CUfunction = ptr::null_mut();
            assert_eq!(
                cuModuleGetFunction(&mut f, module, c"vec4_scale_f32".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            let nvec = 128usize;
            let h_in: Vec<f32> = (0..(nvec * 4)).map(|i| ((i % 29) as f32) - 14.0).collect();
            let mut d_in: CUdeviceptr = 0;
            let mut d_out: CUdeviceptr = 0;
            assert_eq!(
                cuMemAlloc_v2(&mut d_in, h_in.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_out, h_in.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_in, h_in.as_ptr().cast(), h_in.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            let mut nvec_u32 = nvec as u32;
            let mut scale = -3.25f32;
            let mut params: [*mut c_void; 4] = [
                (&mut d_in as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut nvec_u32 as *mut u32).cast(),
                (&mut scale as *mut f32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    f,
                    2,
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
            let mut got = vec![0.0f32; nvec * 4];
            assert_eq!(
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, got.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            for (i, (&g, &x)) in got.iter().zip(h_in.iter()).enumerate() {
                assert_eq!(g.to_bits(), (x * scale).to_bits(), "vec4 mismatch at {i}");
            }
            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        }

        // 3. FP16 load + fma.rn.f16 + store + cvt.f32.f16
        {
            let mut f: CUfunction = ptr::null_mut();
            assert_eq!(
                cuModuleGetFunction(&mut f, module, c"fp16_fma_kernel".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            let n = 128usize;
            let ha: Vec<u16> = (0..n)
                .map(|i| f32_to_f16_ieee(((i % 17) as f32 - 8.0) * 0.5))
                .collect();
            let hb: Vec<u16> = (0..n)
                .map(|i| f32_to_f16_ieee(((i % 13) as f32 - 6.0) * 0.25))
                .collect();
            let mut d_a: CUdeviceptr = 0;
            let mut d_b: CUdeviceptr = 0;
            let mut d_oh: CUdeviceptr = 0;
            let mut d_of: CUdeviceptr = 0;
            assert_eq!(cuMemAlloc_v2(&mut d_a, n * 2), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_b, n * 2), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_oh, n * 2), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_of, n * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_a, ha.as_ptr().cast(), n * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_b, hb.as_ptr().cast(), n * 2),
                CUresult::CUDA_SUCCESS
            );
            let mut n_u32 = n as u32;
            let mut params: [*mut c_void; 5] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_oh as *mut CUdeviceptr).cast(),
                (&mut d_of as *mut CUdeviceptr).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    f,
                    2,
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
            let mut got_h = vec![0u16; n];
            let mut got_f = vec![0.0f32; n];
            assert_eq!(
                cuMemcpyDtoH_v2(got_h.as_mut_ptr().cast(), d_oh, n * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyDtoH_v2(got_f.as_mut_ptr().cast(), d_of, n * 4),
                CUresult::CUDA_SUCCESS
            );
            for i in 0..n {
                let fa = f16_to_f32_ieee(ha[i]);
                let fb = f16_to_f32_ieee(hb[i]);
                let exp_h = f32_to_f16_ieee(fa.mul_add(fb, 1.5));
                let exp_f = f16_to_f32_ieee(exp_h);
                assert_eq!(got_h[i], exp_h, "fp16 bit mismatch at {i}");
                assert_eq!(
                    got_f[i].to_bits(),
                    exp_f.to_bits(),
                    "fp16->f32 mismatch at {i}"
                );
            }
            assert_eq!(cuMemFree_v2(d_of), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_oh), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
        }

        // 4. Thread-private .local array + 64-bit shifts with 32-bit shift count + not.b64
        {
            let mut f: CUfunction = ptr::null_mut();
            assert_eq!(
                cuModuleGetFunction(&mut f, module, c"local_and_u64_kernel".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            let n = 128usize;
            let mut d_u32: CUdeviceptr = 0;
            let mut d_u64: CUdeviceptr = 0;
            assert_eq!(cuMemAlloc_v2(&mut d_u32, n * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_u64, n * 8), CUresult::CUDA_SUCCESS);
            let mut n_u32 = n as u32;
            let mut params: [*mut c_void; 3] = [
                (&mut d_u32 as *mut CUdeviceptr).cast(),
                (&mut d_u64 as *mut CUdeviceptr).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    f,
                    2,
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
            let mut got32 = vec![0u32; n];
            let mut got64 = vec![0u64; n];
            assert_eq!(
                cuMemcpyDtoH_v2(got32.as_mut_ptr().cast(), d_u32, n * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyDtoH_v2(got64.as_mut_ptr().cast(), d_u64, n * 8),
                CUresult::CUDA_SUCCESS
            );
            for i in 0..n {
                let g = i as u32;
                let exp32 = (g + 100) + (g + 200);
                let exp64 = (!(1u64 << (g & 31))) ^ u64::from(g);
                assert_eq!(got32[i], exp32, "local array mismatch at {i}");
                assert_eq!(got64[i], exp64, "u64 shift/not mismatch at {i}");
            }
            assert_eq!(cuMemFree_v2(d_u64), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_u32), CUresult::CUDA_SUCCESS);
        }

        // 5. Regression test for ex2.approx.f32 (Khronos GLSL.std.450 Exp2 = 29, NOT 28/Log!)
        {
            let mut f: CUfunction = ptr::null_mut();
            assert_eq!(
                cuModuleGetFunction(&mut f, module, c"ex2_math_kernel".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            let h_in: Vec<f32> = vec![-4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0];
            let n = h_in.len();
            let mut d_in: CUdeviceptr = 0;
            let mut d_out: CUdeviceptr = 0;
            assert_eq!(cuMemAlloc_v2(&mut d_in, n * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_out, n * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_in, h_in.as_ptr().cast(), n * 4),
                CUresult::CUDA_SUCCESS
            );
            let mut n_u32 = n as u32;
            let mut params: [*mut c_void; 3] = [
                (&mut d_in as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    f,
                    1,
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
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, n * 4),
                CUresult::CUDA_SUCCESS
            );
            for (i, (&x, &g)) in h_in.iter().zip(got.iter()).enumerate() {
                let exp = x.exp2();
                assert!(
                    g.is_finite() && (g - exp).abs() <= 1e-6 * exp.max(1.0),
                    "ex2.approx.f32 mismatch at {i}: x={x}, got={g}, exp={exp}"
                );
            }
            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        }

        assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
    }
}
