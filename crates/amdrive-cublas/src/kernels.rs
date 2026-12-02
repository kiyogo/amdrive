//! Built-in PTX 7.0 kernels compiled and executed on AMD Polaris (`gfx803`) by `amdrive-cublas`.

use std::ffi::CString;
use std::fmt::Write as _;
use std::sync::OnceLock;

static SGEMM_REGBLOCK_64X64_PTX: OnceLock<CString> = OnceLock::new();

/// Returns a NUL-terminated PTX 7.0 module containing `amdrive_sgemm_regblock_64x64`,
/// a 16x16-thread CTA (256 threads) computing a 64x64 output tile with 4x4 register
/// blocking per thread, K_TILE=16 in 8704 B Polaris LDS (stride=68), unrolled inner FMA loop,
/// fast interior tile path, exact odd-dimension boundary masking, and beta==0 NaN guard.
pub(crate) fn sgemm_regblock_64x64_ptx() -> &'static CString {
    SGEMM_REGBLOCK_64X64_PTX.get_or_init(|| {
        let mut s = String::with_capacity(24 * 1024);
        s.push_str(
            ".version 7.0\n\
             .target sm_61\n\
             .address_size 64\n\n\
             .visible .entry amdrive_sgemm_regblock_64x64(\n\
                 .param .u64 param_a,\n\
                 .param .u64 param_b,\n\
                 .param .u64 param_c,\n\
                 .param .u32 param_m,\n\
                 .param .u32 param_n,\n\
                 .param .u32 param_k,\n\
                 .param .u32 param_a_s_row,\n\
                 .param .u32 param_a_s_k,\n\
                 .param .u32 param_b_s_k,\n\
                 .param .u32 param_b_s_col,\n\
                 .param .u32 param_ldc,\n\
                 .param .f32 param_alpha,\n\
                 .param .f32 param_beta\n\
             ) {\n\
                 .shared .align 4 .f32 tile_a[1088];\n\
                 .shared .align 4 .f32 tile_b[1088];\n\
                 .reg .pred %p<6>;\n\
                 .reg .u32 %r<32>;\n\
                 .reg .f32 %f<28>;\n\
                 .reg .u64 %rd<14>;\n\
                 ld.param.u64 %rd0, [param_a];\n\
                 ld.param.u64 %rd1, [param_b];\n\
                 ld.param.u64 %rd2, [param_c];\n\
                 ld.param.u32 %r0, [param_m];\n\
                 ld.param.u32 %r1, [param_n];\n\
                 ld.param.u32 %r2, [param_k];\n\
                 ld.param.u32 %r3, [param_a_s_row];\n\
                 ld.param.u32 %r4, [param_a_s_k];\n\
                 ld.param.u32 %r5, [param_b_s_k];\n\
                 ld.param.u32 %r6, [param_b_s_col];\n\
                 ld.param.u32 %r7, [param_ldc];\n\
                 ld.param.f32 %f0, [param_alpha];\n\
                 ld.param.f32 %f1, [param_beta];\n\
                 mov.u32 %r8, %tid.x;\n\
                 mov.u32 %r9, %tid.y;\n\
                 mov.u32 %r28, %ctaid.x;\n\
                 mov.u32 %r29, %ctaid.y;\n\
                 shl.b32 %r12, %r28, 6;\n\
                 shl.b32 %r13, %r29, 6;\n\
                 add.u32 %r10, %r12, %r8;\n\
                 add.u32 %r11, %r13, %r9;\n\
                 add.u32 %r28, %r12, 64;\n\
                 add.u32 %r29, %r13, 64;\n\
                 setp.le.u32 %p0, %r28, %r0;\n\
                 selp.u32 %r30, 1, 0, %p0;\n\
                 setp.le.u32 %p0, %r29, %r1;\n\
                 selp.u32 %r31, 1, 0, %p0;\n\
                 and.b32 %r14, %r30, %r31;\n\
                 // LDS base offsets for write (r24, r25) and read (r26, r27) with stride=68 (1-way bank-padded)\n\
                 mov.u32 %r28, tile_a;\n\
                 mov.u32 %r29, tile_b;\n\
                 mul.lo.u32 %r30, %r9, 68;\n\
                 add.u32 %r30, %r30, %r8;\n\
                 shl.b32 %r30, %r30, 2;\n\
                 add.u32 %r24, %r28, %r30;\n\
                 mul.lo.u32 %r31, %r8, 68;\n\
                 add.u32 %r31, %r31, %r9;\n\
                 shl.b32 %r31, %r31, 2;\n\
                 add.u32 %r25, %r29, %r31;\n\
                 shl.b32 %r30, %r8, 2;\n\
                 add.u32 %r26, %r28, %r30;\n\
                 shl.b32 %r31, %r9, 2;\n\
                 add.u32 %r27, %r29, %r31;\n\
                 // Stride steps in bytes: rd3=16*a_s_k*4, rd4=16*b_s_k*4, rd7=16*a_s_row*4, rd8=16*b_s_col*4\n\
                 mul.lo.u32 %r28, %r4, 64;\n\
                 cvt.u64.u32 %rd3, %r28;\n\
                 mul.lo.u32 %r29, %r5, 64;\n\
                 cvt.u64.u32 %rd4, %r29;\n\
                 mul.lo.u32 %r28, %r3, 64;\n\
                 cvt.u64.u32 %rd7, %r28;\n\
                 mul.lo.u32 %r29, %r6, 64;\n\
                 cvt.u64.u32 %rd8, %r29;\n\
                 // Fast global pointers rd5=A[row0, ty], rd6=B[tx, col0] at t=0\n\
                 mul.lo.u32 %r28, %r10, %r3;\n\
                 mad.lo.u32 %r28, %r9, %r4, %r28;\n\
                 mad.wide.u32 %rd5, %r28, 4, %rd0;\n\
                 mul.lo.u32 %r29, %r11, %r6;\n\
                 mad.lo.u32 %r29, %r8, %r5, %r29;\n\
                 mad.wide.u32 %rd6, %r29, 4, %rd1;\n",
        );

        // Zero all 16 accumulators %f2..%f17
        for idx in 2..18u32 {
            let _ = writeln!(s, "    mov.f32 %f{idx}, 0.0;");
        }

        // K-tile outer loop
        s.push_str(
            "    mov.u32 %r15, 0;\n\
             L_RB_TILE:\n\
                 setp.ge.u32 %p2, %r15, %r2;\n\
                 @%p2 bra L_RB_DONE;\n\
                 add.u32 %r28, %r15, 16;\n\
                 setp.le.u32 %p0, %r28, %r2;\n\
                 selp.u32 %r29, 1, 0, %p0;\n\
                 and.b32 %r30, %r14, %r29;\n\
                 setp.ne.u32 %p3, %r30, 0;\n\
                 @!%p3 bra L_RB_NOT_FAST;\n\
                 add.u64 %rd9, %rd5, %rd7;\n\
                 add.u64 %rd10, %rd9, %rd7;\n\
                 add.u64 %rd11, %rd10, %rd7;\n\
                 ld.global.f32 %f18, [%rd5];\n\
                 ld.global.f32 %f19, [%rd9];\n\
                 ld.global.f32 %f20, [%rd10];\n\
                 ld.global.f32 %f21, [%rd11];\n\
                 add.u64 %rd9, %rd6, %rd8;\n\
                 add.u64 %rd10, %rd9, %rd8;\n\
                 add.u64 %rd11, %rd10, %rd8;\n\
                 ld.global.f32 %f22, [%rd6];\n\
                 ld.global.f32 %f23, [%rd9];\n\
                 ld.global.f32 %f24, [%rd10];\n\
                 ld.global.f32 %f25, [%rd11];\n\
             L_RB_NOT_FAST:\n\
                 @%p3 bra L_RB_LOADS_DONE;\n\
                 add.u32 %r28, %r15, %r9;\n\
                 setp.lt.u32 %p4, %r28, %r2;\n\
                 mul.lo.u32 %r30, %r28, %r4;\n",
        );

        for step in 0..4u32 {
            let off = step * 16;
            let _ = writeln!(
                s,
                "    mov.f32 %f{freg}, 0.0;\n\
                     add.u32 %r28, %r10, {off};\n\
                     setp.lt.u32 %p0, %r28, %r0;\n\
                     @!%p0 bra L_RB_SKIPA_{step};\n\
                     @!%p4 bra L_RB_SKIPA_{step};\n\
                     mad.lo.u32 %r31, %r28, %r3, %r30;\n\
                     mad.wide.u32 %rd13, %r31, 4, %rd0;\n\
                     ld.global.f32 %f{freg}, [%rd13];\n\
                 L_RB_SKIPA_{step}:",
                freg = 18 + step
            );
        }
        s.push_str(
            "    add.u32 %r29, %r15, %r8;\n\
                 setp.lt.u32 %p4, %r29, %r2;\n\
                 mul.lo.u32 %r30, %r29, %r5;\n",
        );
        for step in 0..4u32 {
            let off = step * 16;
            let _ = writeln!(
                s,
                "    mov.f32 %f{freg}, 0.0;\n\
                     add.u32 %r28, %r11, {off};\n\
                     setp.lt.u32 %p0, %r28, %r1;\n\
                     @!%p0 bra L_RB_SKIPB_{step};\n\
                     @!%p4 bra L_RB_SKIPB_{step};\n\
                     mad.lo.u32 %r31, %r28, %r6, %r30;\n\
                     mad.wide.u32 %rd13, %r31, 4, %rd1;\n\
                     ld.global.f32 %f{freg}, [%rd13];\n\
                 L_RB_SKIPB_{step}:",
                freg = 22 + step
            );
        }
        s.push_str("L_RB_LOADS_DONE:\n");

        for step in 0..4u32 {
            let off_bytes = step * 16 * 4;
            let _ = writeln!(
                s,
                "    st.shared.f32 [%r24 + {off_bytes}], %f{};\n\
                     st.shared.f32 [%r25 + {off_bytes}], %f{};",
                18 + step,
                22 + step
            );
        }
        s.push_str("    bar.sync 0;\n");

        // Fully unrolled K_TILE=16 outer-product FMA accumulation (256 FMAs per K-tile)
        for p in 0..16u32 {
            for r in 0..4u32 {
                let off = (p * 68 + r * 16) * 4;
                let _ = writeln!(s, "    ld.shared.f32 %f{}, [%r26 + {off}];", 18 + r);
            }
            for c in 0..4u32 {
                let off = (p * 68 + c * 16) * 4;
                let _ = writeln!(s, "    ld.shared.f32 %f{}, [%r27 + {off}];", 22 + c);
            }
            for r in 0..4u32 {
                for c in 0..4u32 {
                    let acc = 2 + r * 4 + c;
                    let _ = writeln!(
                        s,
                        "    fma.rn.f32 %f{acc}, %f{}, %f{}, %f{acc};",
                        18 + r,
                        22 + c
                    );
                }
            }
        }

        s.push_str(
            "    bar.sync 0;\n\
                 add.u64 %rd5, %rd5, %rd3;\n\
                 add.u64 %rd6, %rd6, %rd4;\n\
                 add.u32 %r15, %r15, 16;\n\
                 bra L_RB_TILE;\n\
             L_RB_DONE:\n\
                 setp.ne.f32 %p1, %f1, 0.0;\n",
        );

        // Epilogue: C[row, col] = alpha * acc + beta * C[row, col] with beta==0 NaN guard
        for c in 0..4u32 {
            let col_off = c * 16;
            let _ = writeln!(
                s,
                "    add.u32 %r29, %r11, {col_off};\n\
                     setp.lt.u32 %p0, %r29, %r1;\n\
                     @!%p0 bra L_RB_SKIP_COL_{c};\n\
                     mul.lo.u32 %r30, %r29, %r7;",
            );
            for r in 0..4u32 {
                let row_off = r * 16;
                let acc = 2 + r * 4 + c;
                let _ = writeln!(
                    s,
                    "    add.u32 %r28, %r10, {row_off};\n\
                         setp.lt.u32 %p4, %r28, %r0;\n\
                         @!%p4 bra L_RB_SKIP_C_{r}_{c};\n\
                         add.u32 %r31, %r28, %r30;\n\
                         mad.wide.u32 %rd13, %r31, 4, %rd2;\n\
                         mov.f32 %f26, 0.0;\n\
                         @%p1 ld.global.f32 %f26, [%rd13];\n\
                         mul.f32 %f27, %f1, %f26;\n\
                         fma.rn.f32 %f27, %f0, %f{acc}, %f27;\n\
                         st.global.f32 [%rd13], %f27;\n\
                     L_RB_SKIP_C_{r}_{c}:",
                );
            }
            let _ = writeln!(s, "L_RB_SKIP_COL_{c}:");
        }

        s.push_str("    ret;\n}\n");
        CString::new(s).expect("valid regblock PTX without interior NUL")
    })
}

pub(crate) const CUBLAS_KERNELS_PTX: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_61\n",
    ".address_size 64\n\n",
    // 1. SSCAL: x[i * incx] *= alpha
    ".visible .entry amdrive_sscal(\n",
    "    .param .u64 param_x,\n",
    "    .param .u32 param_n,\n",
    "    .param .u32 param_incx,\n",
    "    .param .f32 param_alpha\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<8>;\n",
    "    .reg .f32 %f<3>;\n",
    "    .reg .u64 %rd<5>;\n",
    "    ld.param.u64 %rd1, [param_x];\n",
    "    ld.param.u32 %r1, [param_n];\n",
    "    ld.param.u32 %r2, [param_incx];\n",
    "    ld.param.f32 %f1, [param_alpha];\n",
    "    mov.u32 %r3, %ctaid.x;\n",
    "    mov.u32 %r4, %ntid.x;\n",
    "    mov.u32 %r5, %tid.x;\n",
    "    mad.lo.s32 %r6, %r3, %r4, %r5;\n",
    "    setp.ge.u32 %p1, %r6, %r1;\n",
    "    @%p1 bra L_EXIT;\n",
    "    cvta.to.global.u64 %rd2, %rd1;\n",
    "    mul.lo.u32 %r7, %r6, %r2;\n",
    "    mul.wide.u32 %rd3, %r7, 4;\n",
    "    add.s64 %rd4, %rd2, %rd3;\n",
    "    ld.global.f32 %f2, [%rd4];\n",
    "    mul.f32 %f2, %f2, %f1;\n",
    "    st.global.f32 [%rd4], %f2;\n",
    "L_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    // 2. SAXPY: y[i * incy] = fma(alpha, x[i * incx], y[i * incy])
    ".visible .entry amdrive_saxpy(\n",
    "    .param .u64 param_x,\n",
    "    .param .u64 param_y,\n",
    "    .param .u32 param_n,\n",
    "    .param .u32 param_incx,\n",
    "    .param .u32 param_incy,\n",
    "    .param .f32 param_alpha\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<10>;\n",
    "    .reg .f32 %f<4>;\n",
    "    .reg .u64 %rd<8>;\n",
    "    ld.param.u64 %rd1, [param_x];\n",
    "    ld.param.u64 %rd2, [param_y];\n",
    "    ld.param.u32 %r1, [param_n];\n",
    "    ld.param.u32 %r2, [param_incx];\n",
    "    ld.param.u32 %r3, [param_incy];\n",
    "    ld.param.f32 %f1, [param_alpha];\n",
    "    mov.u32 %r4, %ctaid.x;\n",
    "    mov.u32 %r5, %ntid.x;\n",
    "    mov.u32 %r6, %tid.x;\n",
    "    mad.lo.s32 %r7, %r4, %r5, %r6;\n",
    "    setp.ge.u32 %p1, %r7, %r1;\n",
    "    @%p1 bra L_EXIT;\n",
    "    cvta.to.global.u64 %rd3, %rd1;\n",
    "    cvta.to.global.u64 %rd4, %rd2;\n",
    "    mul.lo.u32 %r8, %r7, %r2;\n",
    "    mul.wide.u32 %rd5, %r8, 4;\n",
    "    add.s64 %rd6, %rd3, %rd5;\n",
    "    ld.global.f32 %f2, [%rd6];\n",
    "    mul.lo.u32 %r9, %r7, %r3;\n",
    "    mul.wide.u32 %rd5, %r9, 4;\n",
    "    add.s64 %rd7, %rd4, %rd5;\n",
    "    ld.global.f32 %f3, [%rd7];\n",
    "    fma.rn.f32 %f3, %f1, %f2, %f3;\n",
    "    st.global.f32 [%rd7], %f3;\n",
    "L_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    // 3. SDOT partial block reduction (.shared LDS tree sum across 64 lanes)
    ".visible .entry amdrive_sdot_partial(\n",
    "    .param .u64 param_x,\n",
    "    .param .u64 param_y,\n",
    "    .param .u64 param_partial,\n",
    "    .param .u32 param_n,\n",
    "    .param .u32 param_incx,\n",
    "    .param .u32 param_incy\n",
    ") {\n",
    "    .shared .align 4 .f32 sdata[64];\n",
    "    .reg .pred %p<5>;\n",
    "    .reg .u32 %r<16>;\n",
    "    .reg .f32 %f<6>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    ld.param.u64 %rd1, [param_x];\n",
    "    ld.param.u64 %rd2, [param_y];\n",
    "    ld.param.u64 %rd3, [param_partial];\n",
    "    ld.param.u32 %r1, [param_n];\n",
    "    ld.param.u32 %r2, [param_incx];\n",
    "    ld.param.u32 %r3, [param_incy];\n",
    "    mov.u32 %r4, %ctaid.x;\n",
    "    mov.u32 %r5, %ntid.x;\n",
    "    mov.u32 %r6, %tid.x;\n",
    "    mad.lo.s32 %r7, %r4, %r5, %r6;\n",
    "    cvta.to.global.u64 %rd4, %rd1;\n",
    "    cvta.to.global.u64 %rd5, %rd2;\n",
    "    cvta.to.global.u64 %rd6, %rd3;\n",
    "    mov.f32 %f1, 0.0;\n",
    "    setp.ge.u32 %p1, %r7, %r1;\n",
    "    @%p1 bra L_STORE_SH;\n",
    "    mul.lo.u32 %r8, %r7, %r2;\n",
    "    mul.wide.u32 %rd7, %r8, 4;\n",
    "    add.s64 %rd8, %rd4, %rd7;\n",
    "    ld.global.f32 %f2, [%rd8];\n",
    "    mul.lo.u32 %r9, %r7, %r3;\n",
    "    mul.wide.u32 %rd7, %r9, 4;\n",
    "    add.s64 %rd9, %rd5, %rd7;\n",
    "    ld.global.f32 %f3, [%rd9];\n",
    "    mul.f32 %f1, %f2, %f3;\n",
    "L_STORE_SH:\n",
    "    mov.u32 %r10, sdata;\n",
    "    shl.b32 %r11, %r6, 2;\n",
    "    add.u32 %r12, %r10, %r11;\n",
    "    st.shared.f32 [%r12], %f1;\n",
    "    bar.sync 0;\n",
    "    shr.u32 %r13, %r5, 1;\n",
    "L_RED:\n",
    "    setp.eq.u32 %p2, %r13, 0;\n",
    "    @%p2 bra L_DONE;\n",
    "    setp.ge.u32 %p3, %r6, %r13;\n",
    "    @%p3 bra L_STEP;\n",
    "    add.u32 %r14, %r6, %r13;\n",
    "    shl.b32 %r15, %r14, 2;\n",
    "    add.u32 %r15, %r10, %r15;\n",
    "    ld.shared.f32 %f4, [%r12];\n",
    "    ld.shared.f32 %f5, [%r15];\n",
    "    add.f32 %f4, %f4, %f5;\n",
    "    st.shared.f32 [%r12], %f4;\n",
    "L_STEP:\n",
    "    bar.sync 0;\n",
    "    shr.u32 %r13, %r13, 1;\n",
    "    bra L_RED;\n",
    "L_DONE:\n",
    "    setp.ne.u32 %p4, %r6, 0;\n",
    "    @%p4 bra L_EXIT;\n",
    "    ld.shared.f32 %f4, [%r10];\n",
    "    mul.wide.u32 %rd7, %r4, 4;\n",
    "    add.s64 %rd8, %rd6, %rd7;\n",
    "    st.global.f32 [%rd8], %f4;\n",
    "L_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    // 4. Column-major SGEMM with generalized strides supporting all NN/NT/TN/TT transpose modes:
    //    C[row + col * ldc] = alpha * sum_p A[row*a_s_row + p*a_s_k] * B[p*b_s_k + col*b_s_col]
    //                       + beta * C[row + col * ldc]
    ".visible .entry amdrive_sgemm_colmajor(\n",
    "    .param .u64 param_a,\n",
    "    .param .u64 param_b,\n",
    "    .param .u64 param_c,\n",
    "    .param .u32 param_m,\n",
    "    .param .u32 param_n,\n",
    "    .param .u32 param_k,\n",
    "    .param .u32 param_a_s_row,\n",
    "    .param .u32 param_a_s_k,\n",
    "    .param .u32 param_b_s_k,\n",
    "    .param .u32 param_b_s_col,\n",
    "    .param .u32 param_ldc,\n",
    "    .param .f32 param_alpha,\n",
    "    .param .f32 param_beta\n",
    ") {\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .u32 %r<22>;\n",
    "    .reg .f32 %f<8>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    ld.param.u64 %rd1, [param_a];\n",
    "    ld.param.u64 %rd2, [param_b];\n",
    "    ld.param.u64 %rd3, [param_c];\n",
    "    ld.param.u32 %r1, [param_m];\n",
    "    ld.param.u32 %r2, [param_n];\n",
    "    ld.param.u32 %r3, [param_k];\n",
    "    ld.param.u32 %r4, [param_a_s_row];\n",
    "    ld.param.u32 %r5, [param_a_s_k];\n",
    "    ld.param.u32 %r6, [param_b_s_k];\n",
    "    ld.param.u32 %r7, [param_b_s_col];\n",
    "    ld.param.u32 %r8, [param_ldc];\n",
    "    ld.param.f32 %f1, [param_alpha];\n",
    "    ld.param.f32 %f2, [param_beta];\n",
    "    // row = blockIdx.x * blockDim.x + threadIdx.x (0..M)\n",
    "    mov.u32 %r9, %ctaid.x;\n",
    "    mov.u32 %r10, %ntid.x;\n",
    "    mov.u32 %r11, %tid.x;\n",
    "    mad.lo.s32 %r12, %r9, %r10, %r11;\n",
    "    // col = blockIdx.y * blockDim.y + threadIdx.y (0..N)\n",
    "    mov.u32 %r13, %ctaid.y;\n",
    "    mov.u32 %r14, %ntid.y;\n",
    "    mov.u32 %r15, %tid.y;\n",
    "    mad.lo.s32 %r16, %r13, %r14, %r15;\n",
    "    setp.ge.u32 %p1, %r12, %r1;\n",
    "    @%p1 bra L_EXIT;\n",
    "    setp.ge.u32 %p2, %r16, %r2;\n",
    "    @%p2 bra L_EXIT;\n",
    "    cvta.to.global.u64 %rd4, %rd1;\n",
    "    cvta.to.global.u64 %rd5, %rd2;\n",
    "    cvta.to.global.u64 %rd6, %rd3;\n",
    "    mul.lo.u32 %r17, %r12, %r4;\n", // row * a_s_row
    "    mul.lo.u32 %r18, %r16, %r7;\n", // col * b_s_col
    "    mov.f32 %f3, 0.0;\n",
    "    mov.u32 %r19, 0;\n",
    "L_LOOP:\n",
    "    setp.ge.u32 %p3, %r19, %r3;\n",
    "    @%p3 bra L_STORE;\n",
    "    mad.lo.s32 %r20, %r19, %r5, %r17;\n",
    "    mul.wide.u32 %rd7, %r20, 4;\n",
    "    add.s64 %rd8, %rd4, %rd7;\n",
    "    ld.global.f32 %f4, [%rd8];\n",
    "    mad.lo.s32 %r21, %r19, %r6, %r18;\n",
    "    mul.wide.u32 %rd9, %r21, 4;\n",
    "    add.s64 %rd10, %rd5, %rd9;\n",
    "    ld.global.f32 %f5, [%rd10];\n",
    "    fma.rn.f32 %f3, %f4, %f5, %f3;\n",
    "    add.u32 %r19, %r19, 1;\n",
    "    bra L_LOOP;\n",
    "L_STORE:\n",
    "    mad.lo.s32 %r20, %r16, %r8, %r12;\n", // row + col * ldc
    "    mul.wide.u32 %rd7, %r20, 4;\n",
    "    add.s64 %rd11, %rd6, %rd7;\n",
    "    ld.global.f32 %f6, [%rd11];\n",
    "    mul.f32 %f7, %f2, %f6;\n",
    "    fma.rn.f32 %f7, %f1, %f3, %f7;\n",
    "    st.global.f32 [%rd11], %f7;\n",
    "L_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    // 5. SCOPY: y[i * incy] = x[i * incx]
    ".visible .entry amdrive_scopy(\n",
    "    .param .u64 param_x,\n",
    "    .param .u64 param_y,\n",
    "    .param .u32 param_n,\n",
    "    .param .u32 param_incx,\n",
    "    .param .u32 param_incy\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<10>;\n",
    "    .reg .f32 %f<2>;\n",
    "    .reg .u64 %rd<7>;\n",
    "    ld.param.u64 %rd1, [param_x];\n",
    "    ld.param.u64 %rd2, [param_y];\n",
    "    ld.param.u32 %r1, [param_n];\n",
    "    ld.param.u32 %r2, [param_incx];\n",
    "    ld.param.u32 %r3, [param_incy];\n",
    "    mov.u32 %r4, %ctaid.x;\n",
    "    mov.u32 %r5, %ntid.x;\n",
    "    mov.u32 %r6, %tid.x;\n",
    "    mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    setp.ge.u32 %p1, %r7, %r1;\n",
    "    @%p1 bra L_CPY_EXIT;\n",
    "    mul.lo.u32 %r8, %r7, %r2;\n",
    "    mad.wide.u32 %rd3, %r8, 4, %rd1;\n",
    "    ld.global.f32 %f1, [%rd3];\n",
    "    mul.lo.u32 %r9, %r7, %r3;\n",
    "    mad.wide.u32 %rd4, %r9, 4, %rd2;\n",
    "    st.global.f32 [%rd4], %f1;\n",
    "L_CPY_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    // 6. SGEMV: y[row*incy] = alpha * sum_{j=0..cols-1} A[row*a_s_row + j*a_s_col] * x[j*incx] + beta * y[row*incy]
    ".visible .entry amdrive_sgemv(\n",
    "    .param .u64 param_a,\n",
    "    .param .u64 param_x,\n",
    "    .param .u64 param_y,\n",
    "    .param .u32 param_rows,\n",
    "    .param .u32 param_cols,\n",
    "    .param .u32 param_a_s_row,\n",
    "    .param .u32 param_a_s_col,\n",
    "    .param .u32 param_incx,\n",
    "    .param .u32 param_incy,\n",
    "    .param .f32 param_alpha,\n",
    "    .param .f32 param_beta\n",
    ") {\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .u32 %r<18>;\n",
    "    .reg .f32 %f<8>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    ld.param.u64 %rd1, [param_a];\n",
    "    ld.param.u64 %rd2, [param_x];\n",
    "    ld.param.u64 %rd3, [param_y];\n",
    "    ld.param.u32 %r1, [param_rows];\n",
    "    ld.param.u32 %r2, [param_cols];\n",
    "    ld.param.u32 %r3, [param_a_s_row];\n",
    "    ld.param.u32 %r4, [param_a_s_col];\n",
    "    ld.param.u32 %r5, [param_incx];\n",
    "    ld.param.u32 %r6, [param_incy];\n",
    "    ld.param.f32 %f1, [param_alpha];\n",
    "    ld.param.f32 %f2, [param_beta];\n",
    "    mov.u32 %r7, %ctaid.x;\n",
    "    mov.u32 %r8, %ntid.x;\n",
    "    mov.u32 %r9, %tid.x;\n",
    "    mad.lo.u32 %r10, %r7, %r8, %r9;\n",
    "    setp.ge.u32 %p1, %r10, %r1;\n",
    "    @%p1 bra L_MV_EXIT;\n",
    "    mul.lo.u32 %r11, %r10, %r3;\n",
    "    mov.f32 %f3, 0.0;\n",
    "    mov.u32 %r12, 0;\n",
    "L_MV_LOOP:\n",
    "    setp.ge.u32 %p2, %r12, %r2;\n",
    "    @%p2 bra L_MV_STORE;\n",
    "    mad.lo.u32 %r13, %r12, %r4, %r11;\n",
    "    mad.wide.u32 %rd4, %r13, 4, %rd1;\n",
    "    ld.global.f32 %f4, [%rd4];\n",
    "    mul.lo.u32 %r14, %r12, %r5;\n",
    "    mad.wide.u32 %rd5, %r14, 4, %rd2;\n",
    "    ld.global.f32 %f5, [%rd5];\n",
    "    fma.rn.f32 %f3, %f4, %f5, %f3;\n",
    "    add.u32 %r12, %r12, 1;\n",
    "    bra L_MV_LOOP;\n",
    "L_MV_STORE:\n",
    "    mul.lo.u32 %r15, %r10, %r6;\n",
    "    mad.wide.u32 %rd6, %r15, 4, %rd3;\n",
    "    mov.f32 %f6, 0.0;\n",
    "    setp.ne.f32 %p3, %f2, 0.0;\n",
    "    @%p3 ld.global.f32 %f6, [%rd6];\n",
    "    mul.f32 %f7, %f2, %f6;\n",
    "    fma.rn.f32 %f7, %f1, %f3, %f7;\n",
    "    st.global.f32 [%rd6], %f7;\n",
    "L_MV_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    // 7. Optimized 16x16 .shared LDS-Tiled Column-Major SGEMM (blockDim = 16x16x1 = 256 threads)
    //    Reuses each global A/B element 16x from 2 KiB Polaris LDS; handles arbitrary M, N, K
    //    (non-multiples of 16) with full boundary masking and uniform bar.sync 0 reconvergence.
    ".visible .entry amdrive_sgemm_tiled16(\n",
    "    .param .u64 param_a,\n",
    "    .param .u64 param_b,\n",
    "    .param .u64 param_c,\n",
    "    .param .u32 param_m,\n",
    "    .param .u32 param_n,\n",
    "    .param .u32 param_k,\n",
    "    .param .u32 param_a_s_row,\n",
    "    .param .u32 param_a_s_k,\n",
    "    .param .u32 param_b_s_k,\n",
    "    .param .u32 param_b_s_col,\n",
    "    .param .u32 param_ldc,\n",
    "    .param .f32 param_alpha,\n",
    "    .param .f32 param_beta\n",
    ") {\n",
    "    .shared .align 4 .f32 tile_a[256];\n",
    "    .shared .align 4 .f32 tile_b[256];\n",
    "    .reg .pred %p<10>;\n",
    "    .reg .u32 %r<32>;\n",
    "    .reg .f32 %f<10>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    ld.param.u64 %rd1, [param_a];\n",
    "    ld.param.u64 %rd2, [param_b];\n",
    "    ld.param.u64 %rd3, [param_c];\n",
    "    ld.param.u32 %r1, [param_m];\n",
    "    ld.param.u32 %r2, [param_n];\n",
    "    ld.param.u32 %r3, [param_k];\n",
    "    ld.param.u32 %r4, [param_a_s_row];\n",
    "    ld.param.u32 %r5, [param_a_s_k];\n",
    "    ld.param.u32 %r6, [param_b_s_k];\n",
    "    ld.param.u32 %r7, [param_b_s_col];\n",
    "    ld.param.u32 %r8, [param_ldc];\n",
    "    ld.param.f32 %f1, [param_alpha];\n",
    "    ld.param.f32 %f2, [param_beta];\n",
    "    // tx = tid.x (0..15), ty = tid.y (0..15), row = ctaid.x*16 + tx, col = ctaid.y*16 + ty\n",
    "    mov.u32 %r9, %tid.x;\n",
    "    mov.u32 %r10, %tid.y;\n",
    "    mov.u32 %r11, %ctaid.x;\n",
    "    mov.u32 %r12, %ctaid.y;\n",
    "    shl.b32 %r13, %r11, 4;\n",
    "    add.u32 %r13, %r13, %r9;\n", // %r13 = row
    "    shl.b32 %r14, %r12, 4;\n",
    "    add.u32 %r14, %r14, %r10;\n",   // %r14 = col
    "    mul.lo.u32 %r15, %r13, %r4;\n", // %r15 = row * a_s_row
    "    mul.lo.u32 %r16, %r14, %r7;\n", // %r16 = col * b_s_col
    "    setp.lt.u32 %p1, %r13, %r1;\n", // %p1 = (row < M)
    "    setp.lt.u32 %p2, %r14, %r2;\n", // %p2 = (col < N)
    "    // Shared write offset: (ty*16 + tx) * 4\n",
    "    shl.b32 %r17, %r10, 4;\n",
    "    add.u32 %r17, %r17, %r9;\n",
    "    shl.b32 %r18, %r17, 2;\n", // %r18 = my_tile_byte_off
    "    mov.u32 %r19, tile_a;\n",
    "    mov.u32 %r20, tile_b;\n",
    "    add.u32 %r21, %r19, %r18;\n", // &tile_a[ty*16 + tx]
    "    add.u32 %r22, %r20, %r18;\n", // &tile_b[ty*16 + tx]
    "    mov.f32 %f3, 0.0;\n",         // accumulator
    "    mov.u32 %r23, 0;\n",          // t = 0 (K tile base)
    "L_TILE:\n",
    "    setp.ge.u32 %p3, %r23, %r3;\n",
    "    @%p3 bra L_T_DONE;\n",
    "    // Load A[row, t + ty] into tile_a[ty*16 + tx]\n",
    "    add.u32 %r24, %r23, %r10;\n", // k_a = t + ty
    "    mov.f32 %f4, 0.0;\n",
    "    setp.lt.u32 %p4, %r24, %r3;\n",
    "    @!%p1 bra L_SKIP_A;\n",
    "    @!%p4 bra L_SKIP_A;\n",
    "    mad.lo.u32 %r25, %r24, %r5, %r15;\n",
    "    mad.wide.u32 %rd4, %r25, 4, %rd1;\n",
    "    ld.global.f32 %f4, [%rd4];\n",
    "L_SKIP_A:\n",
    "    st.shared.f32 [%r21], %f4;\n",
    "    // Load B[t + tx, col] into tile_b[ty*16 + tx]\n",
    "    add.u32 %r26, %r23, %r9;\n", // k_b = t + tx
    "    mov.f32 %f5, 0.0;\n",
    "    setp.lt.u32 %p5, %r26, %r3;\n",
    "    @!%p2 bra L_SKIP_B;\n",
    "    @!%p5 bra L_SKIP_B;\n",
    "    mad.lo.u32 %r27, %r26, %r6, %r16;\n",
    "    mad.wide.u32 %rd5, %r27, 4, %rd2;\n",
    "    ld.global.f32 %f5, [%rd5];\n",
    "L_SKIP_B:\n",
    "    st.shared.f32 [%r22], %f5;\n",
    "    bar.sync 0;\n",
    "    // Inner FMA loop over p = 0..16\n",
    "    mov.u32 %r28, 0;\n",
    "L_INNER:\n",
    "    setp.ge.u32 %p6, %r28, 16;\n",
    "    @%p6 bra L_INNER_END;\n",
    "    // tile_a[p*16 + tx]\n",
    "    shl.b32 %r29, %r28, 4;\n",
    "    add.u32 %r29, %r29, %r9;\n",
    "    shl.b32 %r29, %r29, 2;\n",
    "    add.u32 %r29, %r19, %r29;\n",
    "    ld.shared.f32 %f6, [%r29];\n",
    "    // tile_b[ty*16 + p]\n",
    "    shl.b32 %r30, %r10, 4;\n",
    "    add.u32 %r30, %r30, %r28;\n",
    "    shl.b32 %r30, %r30, 2;\n",
    "    add.u32 %r30, %r20, %r30;\n",
    "    ld.shared.f32 %f7, [%r30];\n",
    "    fma.rn.f32 %f3, %f6, %f7, %f3;\n",
    "    add.u32 %r28, %r28, 1;\n",
    "    bra L_INNER;\n",
    "L_INNER_END:\n",
    "    bar.sync 0;\n",
    "    add.u32 %r23, %r23, 16;\n",
    "    bra L_TILE;\n",
    "L_T_DONE:\n",
    "    @!%p1 bra L_T_EXIT;\n",
    "    @!%p2 bra L_T_EXIT;\n",
    "    mad.lo.u32 %r31, %r14, %r8, %r13;\n",
    "    mad.wide.u32 %rd6, %r31, 4, %rd3;\n",
    "    mov.f32 %f8, 0.0;\n",
    "    setp.ne.f32 %p7, %f2, 0.0;\n",
    "    @%p7 ld.global.f32 %f8, [%rd6];\n",
    "    mul.f32 %f9, %f2, %f8;\n",
    "    fma.rn.f32 %f9, %f1, %f3, %f9;\n",
    "    st.global.f32 [%rd6], %f9;\n",
    "L_T_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    // 8. FP16xFP16 -> FP32 GEMM (for cublasGemmEx with CUDA_R_16F inputs & CUBLAS_COMPUTE_32F)
    ".visible .entry amdrive_hgemm_f32_out(\n",
    "    .param .u64 param_a,\n",
    "    .param .u64 param_b,\n",
    "    .param .u64 param_c,\n",
    "    .param .u32 param_m,\n",
    "    .param .u32 param_n,\n",
    "    .param .u32 param_k,\n",
    "    .param .u32 param_a_s_row,\n",
    "    .param .u32 param_a_s_k,\n",
    "    .param .u32 param_b_s_k,\n",
    "    .param .u32 param_b_s_col,\n",
    "    .param .u32 param_ldc,\n",
    "    .param .f32 param_alpha,\n",
    "    .param .f32 param_beta\n",
    ") {\n",
    "    .reg .pred %p<5>;\n",
    "    .reg .u32 %r<22>;\n",
    "    .reg .f16 %h<3>;\n",
    "    .reg .f32 %f<8>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    ld.param.u64 %rd1, [param_a];\n",
    "    ld.param.u64 %rd2, [param_b];\n",
    "    ld.param.u64 %rd3, [param_c];\n",
    "    ld.param.u32 %r1, [param_m];\n",
    "    ld.param.u32 %r2, [param_n];\n",
    "    ld.param.u32 %r3, [param_k];\n",
    "    ld.param.u32 %r4, [param_a_s_row];\n",
    "    ld.param.u32 %r5, [param_a_s_k];\n",
    "    ld.param.u32 %r6, [param_b_s_k];\n",
    "    ld.param.u32 %r7, [param_b_s_col];\n",
    "    ld.param.u32 %r8, [param_ldc];\n",
    "    ld.param.f32 %f1, [param_alpha];\n",
    "    ld.param.f32 %f2, [param_beta];\n",
    "    mov.u32 %r9, %ctaid.x;\n",
    "    mov.u32 %r10, %ntid.x;\n",
    "    mov.u32 %r11, %tid.x;\n",
    "    mad.lo.u32 %r12, %r9, %r10, %r11;\n",
    "    mov.u32 %r13, %ctaid.y;\n",
    "    mov.u32 %r14, %ntid.y;\n",
    "    mov.u32 %r15, %tid.y;\n",
    "    mad.lo.u32 %r16, %r13, %r14, %r15;\n",
    "    setp.ge.u32 %p1, %r12, %r1;\n",
    "    @%p1 bra L_H32_EXIT;\n",
    "    setp.ge.u32 %p2, %r16, %r2;\n",
    "    @%p2 bra L_H32_EXIT;\n",
    "    mul.lo.u32 %r17, %r12, %r4;\n",
    "    mul.lo.u32 %r18, %r16, %r7;\n",
    "    mov.f32 %f3, 0.0;\n",
    "    mov.u32 %r19, 0;\n",
    "L_H32_LOOP:\n",
    "    setp.ge.u32 %p3, %r19, %r3;\n",
    "    @%p3 bra L_H32_STORE;\n",
    "    mad.lo.u32 %r20, %r19, %r5, %r17;\n",
    "    mad.wide.u32 %rd4, %r20, 2, %rd1;\n",
    "    ld.global.f16 %h1, [%rd4];\n",
    "    cvt.f32.f16 %f4, %h1;\n",
    "    mad.lo.u32 %r21, %r19, %r6, %r18;\n",
    "    mad.wide.u32 %rd5, %r21, 2, %rd2;\n",
    "    ld.global.f16 %h2, [%rd5];\n",
    "    cvt.f32.f16 %f5, %h2;\n",
    "    fma.rn.f32 %f3, %f4, %f5, %f3;\n",
    "    add.u32 %r19, %r19, 1;\n",
    "    bra L_H32_LOOP;\n",
    "L_H32_STORE:\n",
    "    mad.lo.u32 %r20, %r16, %r8, %r12;\n",
    "    mad.wide.u32 %rd6, %r20, 4, %rd3;\n",
    "    mov.f32 %f6, 0.0;\n",
    "    setp.ne.f32 %p4, %f2, 0.0;\n",
    "    @%p4 ld.global.f32 %f6, [%rd6];\n",
    "    mul.f32 %f7, %f2, %f6;\n",
    "    fma.rn.f32 %f7, %f1, %f3, %f7;\n",
    "    st.global.f32 [%rd6], %f7;\n",
    "L_H32_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    // 9. FP16xFP16 -> FP16 GEMM with FP32 accumulation (cublasGemmEx CUDA_R_16F)
    ".visible .entry amdrive_hgemm_f16_out(\n",
    "    .param .u64 param_a,\n",
    "    .param .u64 param_b,\n",
    "    .param .u64 param_c,\n",
    "    .param .u32 param_m,\n",
    "    .param .u32 param_n,\n",
    "    .param .u32 param_k,\n",
    "    .param .u32 param_a_s_row,\n",
    "    .param .u32 param_a_s_k,\n",
    "    .param .u32 param_b_s_k,\n",
    "    .param .u32 param_b_s_col,\n",
    "    .param .u32 param_ldc,\n",
    "    .param .f32 param_alpha,\n",
    "    .param .f32 param_beta\n",
    ") {\n",
    "    .reg .pred %p<5>;\n",
    "    .reg .u32 %r<22>;\n",
    "    .reg .f16 %h<4>;\n",
    "    .reg .f32 %f<8>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    ld.param.u64 %rd1, [param_a];\n",
    "    ld.param.u64 %rd2, [param_b];\n",
    "    ld.param.u64 %rd3, [param_c];\n",
    "    ld.param.u32 %r1, [param_m];\n",
    "    ld.param.u32 %r2, [param_n];\n",
    "    ld.param.u32 %r3, [param_k];\n",
    "    ld.param.u32 %r4, [param_a_s_row];\n",
    "    ld.param.u32 %r5, [param_a_s_k];\n",
    "    ld.param.u32 %r6, [param_b_s_k];\n",
    "    ld.param.u32 %r7, [param_b_s_col];\n",
    "    ld.param.u32 %r8, [param_ldc];\n",
    "    ld.param.f32 %f1, [param_alpha];\n",
    "    ld.param.f32 %f2, [param_beta];\n",
    "    mov.u32 %r9, %ctaid.x;\n",
    "    mov.u32 %r10, %ntid.x;\n",
    "    mov.u32 %r11, %tid.x;\n",
    "    mad.lo.u32 %r12, %r9, %r10, %r11;\n",
    "    mov.u32 %r13, %ctaid.y;\n",
    "    mov.u32 %r14, %ntid.y;\n",
    "    mov.u32 %r15, %tid.y;\n",
    "    mad.lo.u32 %r16, %r13, %r14, %r15;\n",
    "    setp.ge.u32 %p1, %r12, %r1;\n",
    "    @%p1 bra L_H16_EXIT;\n",
    "    setp.ge.u32 %p2, %r16, %r2;\n",
    "    @%p2 bra L_H16_EXIT;\n",
    "    mul.lo.u32 %r17, %r12, %r4;\n",
    "    mul.lo.u32 %r18, %r16, %r7;\n",
    "    mov.f32 %f3, 0.0;\n",
    "    mov.u32 %r19, 0;\n",
    "L_H16_LOOP:\n",
    "    setp.ge.u32 %p3, %r19, %r3;\n",
    "    @%p3 bra L_H16_STORE;\n",
    "    mad.lo.u32 %r20, %r19, %r5, %r17;\n",
    "    mad.wide.u32 %rd4, %r20, 2, %rd1;\n",
    "    ld.global.f16 %h1, [%rd4];\n",
    "    cvt.f32.f16 %f4, %h1;\n",
    "    mad.lo.u32 %r21, %r19, %r6, %r18;\n",
    "    mad.wide.u32 %rd5, %r21, 2, %rd2;\n",
    "    ld.global.f16 %h2, [%rd5];\n",
    "    cvt.f32.f16 %f5, %h2;\n",
    "    fma.rn.f32 %f3, %f4, %f5, %f3;\n",
    "    add.u32 %r19, %r19, 1;\n",
    "    bra L_H16_LOOP;\n",
    "L_H16_STORE:\n",
    "    mad.lo.u32 %r20, %r16, %r8, %r12;\n",
    "    mad.wide.u32 %rd6, %r20, 2, %rd3;\n",
    "    mov.f32 %f6, 0.0;\n",
    "    setp.ne.f32 %p4, %f2, 0.0;\n",
    "    @!%p4 bra L_H16_ZERO_C;\n",
    "    ld.global.f16 %h3, [%rd6];\n",
    "    cvt.f32.f16 %f6, %h3;\n",
    "L_H16_ZERO_C:\n",
    "    mul.f32 %f7, %f2, %f6;\n",
    "    fma.rn.f32 %f7, %f1, %f3, %f7;\n",
    "    cvt.rn.f16.f32 %h3, %f7;\n",
    "    st.global.f16 [%rd6], %h3;\n",
    "L_H16_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    // 10. Generalized Column-Major Triangular Solver (STRSM):
    //     Solves op_eff(A) * X = alpha * B across `rhs_vecs` independent vectors.
    //     Handles Left/Right, Lower/Upper, NoTrans/Trans, Unit/NonUnit via stride & direction params.
    ".visible .entry amdrive_strsm(\n",
    "    .param .u64 param_a,\n",
    "    .param .u64 param_b,\n",
    "    .param .u32 param_solve_len,\n",
    "    .param .u32 param_rhs_vecs,\n",
    "    .param .u32 param_a_s_i,\n",
    "    .param .u32 param_a_s_j,\n",
    "    .param .u32 param_b_s_i,\n",
    "    .param .u32 param_b_s_vec,\n",
    "    .param .u32 param_backward,\n",
    "    .param .u32 param_unit_diag,\n",
    "    .param .f32 param_alpha\n",
    ") {\n",
    "    .reg .pred %p<7>;\n",
    "    .reg .u32 %r<28>;\n",
    "    .reg .f32 %f<8>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    ld.param.u64 %rd1, [param_a];\n",
    "    ld.param.u64 %rd2, [param_b];\n",
    "    ld.param.u32 %r1, [param_solve_len];\n",
    "    ld.param.u32 %r2, [param_rhs_vecs];\n",
    "    ld.param.u32 %r3, [param_a_s_i];\n",
    "    ld.param.u32 %r4, [param_a_s_j];\n",
    "    ld.param.u32 %r5, [param_b_s_i];\n",
    "    ld.param.u32 %r6, [param_b_s_vec];\n",
    "    ld.param.u32 %r7, [param_backward];\n",
    "    ld.param.u32 %r8, [param_unit_diag];\n",
    "    ld.param.f32 %f1, [param_alpha];\n",
    "    mov.u32 %r9, %ctaid.x;\n",
    "    mov.u32 %r10, %ntid.x;\n",
    "    mov.u32 %r11, %tid.x;\n",
    "    mad.lo.u32 %r12, %r9, %r10, %r11;\n", // %r12 = v (rhs vector index)
    "    setp.ge.u32 %p1, %r12, %r2;\n",
    "    @%p1 bra L_STRSM_EXIT;\n",
    "    mul.lo.u32 %r13, %r12, %r6;\n", // %r13 = b_vec_base = v * b_s_vec
    "    setp.ne.u32 %p2, %r7, 0;\n",    // %p2 = backward
    "    setp.ne.u32 %p3, %r8, 0;\n",    // %p3 = unit_diag
    "    sub.u32 %r14, %r1, 1;\n",       // %r14 = solve_len - 1
    "    mov.u32 %r15, 0;\n",            // %r15 = step
    "L_STRSM_OUTER:\n",
    "    setp.ge.u32 %p4, %r15, %r1;\n",
    "    @%p4 bra L_STRSM_OUTER_END;\n",
    "    sub.u32 %r16, %r14, %r15;\n",
    "    selp.u32 %r17, %r16, %r15, %p2;\n", // %r17 = i
    "    mad.lo.u32 %r18, %r17, %r5, %r13;\n",
    "    mad.wide.u32 %rd3, %r18, 4, %rd2;\n",
    "    ld.global.f32 %f2, [%rd3];\n",
    "    mul.f32 %f3, %f1, %f2;\n",      // %f3 = acc = alpha * B[i, v]
    "    mul.lo.u32 %r19, %r17, %r3;\n", // %r19 = i * a_s_i
    "    mov.u32 %r20, 0;\n",            // %r20 = s
    "L_STRSM_INNER:\n",
    "    setp.ge.u32 %p5, %r20, %r15;\n",
    "    @%p5 bra L_STRSM_INNER_END;\n",
    "    sub.u32 %r21, %r14, %r20;\n",
    "    selp.u32 %r22, %r21, %r20, %p2;\n", // %r22 = k
    "    mad.lo.u32 %r23, %r22, %r4, %r19;\n",
    "    mad.wide.u32 %rd4, %r23, 4, %rd1;\n",
    "    ld.global.f32 %f4, [%rd4];\n", // op_eff(A)[i, k]
    "    mad.lo.u32 %r24, %r22, %r5, %r13;\n",
    "    mad.wide.u32 %rd5, %r24, 4, %rd2;\n",
    "    ld.global.f32 %f5, [%rd5];\n", // X[k, v]
    "    mul.f32 %f6, %f4, %f5;\n",
    "    sub.f32 %f3, %f3, %f6;\n",
    "    add.u32 %r20, %r20, 1;\n",
    "    bra L_STRSM_INNER;\n",
    "L_STRSM_INNER_END:\n",
    "    @%p3 bra L_STRSM_SKIP_DIAG;\n",
    "    mad.lo.u32 %r25, %r17, %r4, %r19;\n",
    "    mad.wide.u32 %rd6, %r25, 4, %rd1;\n",
    "    ld.global.f32 %f7, [%rd6];\n", // op_eff(A)[i, i]
    "    div.rn.f32 %f3, %f3, %f7;\n",
    "L_STRSM_SKIP_DIAG:\n",
    "    st.global.f32 [%rd3], %f3;\n",
    "    add.u32 %r15, %r15, 1;\n",
    "    bra L_STRSM_OUTER;\n",
    "L_STRSM_OUTER_END:\n",
    "L_STRSM_EXIT:\n",
    "    ret;\n",
    "}\n\0"
)
.as_bytes();
