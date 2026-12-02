//! Built-in PTX 7.0 support kernels for `amdrive-cublaslt`:
//! 1. `amdrive_lt_copy2d_f32` / `amdrive_lt_copy2d_f16`: out-of-place `C -> D` strided matrix copy
//! 2. `amdrive_lt_epilogue_f32` / `amdrive_lt_epilogue_f16`: GPU bias addition + ReLU epilogue

use std::ffi::CString;
use std::sync::OnceLock;

static CUBLASLT_PTX: OnceLock<CString> = OnceLock::new();

pub(crate) fn cublaslt_kernels_ptx() -> &'static CString {
    CUBLASLT_PTX.get_or_init(|| {
        let src = ".version 7.0\n\
.target sm_61\n\
.address_size 64\n\n\
// Copy dim0 x dim1 elements from C(ldc) to D(ldd) in 32-bit words (FP32).\n\
// dim0 is contiguous in memory (rows for COL-major, cols for ROW-major).\n\
.visible .entry amdrive_lt_copy2d_f32(\n\
    .param .u64 param_c,\n\
    .param .u64 param_d,\n\
    .param .u32 param_dim0,\n\
    .param .u32 param_dim1,\n\
    .param .u32 param_ldc,\n\
    .param .u32 param_ldd\n\
) {\n\
    .reg .pred %p<3>;\n\
    .reg .u32 %r<10>;\n\
    .reg .f32 %f0;\n\
    .reg .u64 %rd<6>;\n\
    ld.param.u64 %rd0, [param_c];\n\
    ld.param.u64 %rd1, [param_d];\n\
    ld.param.u32 %r0, [param_dim0];\n\
    ld.param.u32 %r1, [param_dim1];\n\
    ld.param.u32 %r2, [param_ldc];\n\
    ld.param.u32 %r3, [param_ldd];\n\
    mov.u32 %r4, %ctaid.x;\n\
    mov.u32 %r5, %ntid.x;\n\
    mov.u32 %r6, %tid.x;\n\
    mad.lo.u32 %r7, %r4, %r5, %r6;\n\
    mov.u32 %r4, %ctaid.y;\n\
    mov.u32 %r5, %ntid.y;\n\
    mov.u32 %r6, %tid.y;\n\
    mad.lo.u32 %r8, %r4, %r5, %r6;\n\
    setp.ge.u32 %p0, %r7, %r0;\n\
    @%p0 bra DONE_COPY32;\n\
    setp.ge.u32 %p1, %r8, %r1;\n\
    @%p1 bra DONE_COPY32;\n\
    mad.lo.u32 %r9, %r8, %r2, %r7;\n\
    cvt.u64.u32 %rd2, %r9;\n\
    shl.b64 %rd2, %rd2, 2;\n\
    add.u64 %rd3, %rd0, %rd2;\n\
    ld.global.f32 %f0, [%rd3];\n\
    mad.lo.u32 %r9, %r8, %r3, %r7;\n\
    cvt.u64.u32 %rd4, %r9;\n\
    shl.b64 %rd4, %rd4, 2;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    st.global.f32 [%rd5], %f0;\n\
DONE_COPY32:\n\
    ret;\n\
}\n\n\
// Copy dim0 x dim1 elements from C(ldc) to D(ldd) in 16-bit elements (FP16).\n\
.visible .entry amdrive_lt_copy2d_f16(\n\
    .param .u64 param_c,\n\
    .param .u64 param_d,\n\
    .param .u32 param_dim0,\n\
    .param .u32 param_dim1,\n\
    .param .u32 param_ldc,\n\
    .param .u32 param_ldd\n\
) {\n\
    .reg .pred %p<3>;\n\
    .reg .u32 %r<10>;\n\
    .reg .u16 %h0;\n\
    .reg .u64 %rd<6>;\n\
    ld.param.u64 %rd0, [param_c];\n\
    ld.param.u64 %rd1, [param_d];\n\
    ld.param.u32 %r0, [param_dim0];\n\
    ld.param.u32 %r1, [param_dim1];\n\
    ld.param.u32 %r2, [param_ldc];\n\
    ld.param.u32 %r3, [param_ldd];\n\
    mov.u32 %r4, %ctaid.x;\n\
    mov.u32 %r5, %ntid.x;\n\
    mov.u32 %r6, %tid.x;\n\
    mad.lo.u32 %r7, %r4, %r5, %r6;\n\
    mov.u32 %r4, %ctaid.y;\n\
    mov.u32 %r5, %ntid.y;\n\
    mov.u32 %r6, %tid.y;\n\
    mad.lo.u32 %r8, %r4, %r5, %r6;\n\
    setp.ge.u32 %p0, %r7, %r0;\n\
    @%p0 bra DONE_COPY16;\n\
    setp.ge.u32 %p1, %r8, %r1;\n\
    @%p1 bra DONE_COPY16;\n\
    mad.lo.u32 %r9, %r8, %r2, %r7;\n\
    cvt.u64.u32 %rd2, %r9;\n\
    shl.b64 %rd2, %rd2, 1;\n\
    add.u64 %rd3, %rd0, %rd2;\n\
    ld.global.u16 %h0, [%rd3];\n\
    mad.lo.u32 %r9, %r8, %r3, %r7;\n\
    cvt.u64.u32 %rd4, %r9;\n\
    shl.b64 %rd4, %rd4, 1;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    st.global.u16 [%rd5], %h0;\n\
DONE_COPY16:\n\
    ret;\n\
}\n\n\
// Apply in-place Bias (+ optional bias vector indexed by logical row) and ReLU on FP32 D.\n\
// flags: bit0 = apply F32 bias, bit1 = apply relu, bit2 = apply F16 bias (mutually exclusive with bit0)\n\
.visible .entry amdrive_lt_epilogue_f32(\n\
    .param .u64 param_d,\n\
    .param .u64 param_bias,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_stride_row,\n\
    .param .u32 param_stride_col,\n\
    .param .u32 param_flags\n\
) {\n\
    .reg .pred %p<6>;\n\
    .reg .u32 %r<12>;\n\
    .reg .u16 %h0;\n\
    .reg .f32 %f<4>;\n\
    .reg .u64 %rd<6>;\n\
    ld.param.u64 %rd0, [param_d];\n\
    ld.param.u64 %rd1, [param_bias];\n\
    ld.param.u32 %r0, [param_rows];\n\
    ld.param.u32 %r1, [param_cols];\n\
    ld.param.u32 %r2, [param_stride_row];\n\
    ld.param.u32 %r3, [param_stride_col];\n\
    ld.param.u32 %r4, [param_flags];\n\
    mov.u32 %r5, %ctaid.x;\n\
    mov.u32 %r6, %ntid.x;\n\
    mov.u32 %r7, %tid.x;\n\
    mad.lo.u32 %r8, %r5, %r6, %r7;\n\
    mov.u32 %r5, %ctaid.y;\n\
    mov.u32 %r6, %ntid.y;\n\
    mov.u32 %r7, %tid.y;\n\
    mad.lo.u32 %r9, %r5, %r6, %r7;\n\
    setp.ge.u32 %p0, %r8, %r0;\n\
    @%p0 bra DONE_EPI32;\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra DONE_EPI32;\n\
    mul.lo.u32 %r10, %r8, %r2;\n\
    mad.lo.u32 %r10, %r9, %r3, %r10;\n\
    cvt.u64.u32 %rd2, %r10;\n\
    shl.b64 %rd2, %rd2, 2;\n\
    add.u64 %rd3, %rd0, %rd2;\n\
    ld.global.f32 %f0, [%rd3];\n\
    and.b32 %r11, %r4, 1;\n\
    setp.eq.u32 %p2, %r11, 0;\n\
    @%p2 bra SKIP_BIAS32_F32;\n\
    cvt.u64.u32 %rd4, %r8;\n\
    shl.b64 %rd4, %rd4, 2;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    ld.global.f32 %f1, [%rd5];\n\
    add.f32 %f0, %f0, %f1;\n\
SKIP_BIAS32_F32:\n\
    and.b32 %r11, %r4, 4;\n\
    setp.eq.u32 %p3, %r11, 0;\n\
    @%p3 bra SKIP_BIAS32_F16;\n\
    cvt.u64.u32 %rd4, %r8;\n\
    shl.b64 %rd4, %rd4, 1;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    ld.global.u16 %h0, [%rd5];\n\
    cvt.f32.f16 %f1, %h0;\n\
    add.f32 %f0, %f0, %f1;\n\
SKIP_BIAS32_F16:\n\
    and.b32 %r11, %r4, 2;\n\
    setp.eq.u32 %p4, %r11, 0;\n\
    @%p4 bra STORE_EPI32;\n\
    mov.f32 %f2, 0f00000000;\n\
    setp.lt.f32 %p5, %f0, %f2;\n\
    selp.f32 %f0, %f2, %f0, %p5;\n\
STORE_EPI32:\n\
    st.global.f32 [%rd3], %f0;\n\
DONE_EPI32:\n\
    ret;\n\
}\n\n\
// Apply in-place Bias and ReLU on FP16 D.\n\
// flags: bit0 = apply F32 bias, bit1 = apply relu, bit2 = apply F16 bias\n\
.visible .entry amdrive_lt_epilogue_f16(\n\
    .param .u64 param_d,\n\
    .param .u64 param_bias,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_stride_row,\n\
    .param .u32 param_stride_col,\n\
    .param .u32 param_flags\n\
) {\n\
    .reg .pred %p<6>;\n\
    .reg .u32 %r<12>;\n\
    .reg .u16 %h<3>;\n\
    .reg .f32 %f<4>;\n\
    .reg .u64 %rd<6>;\n\
    ld.param.u64 %rd0, [param_d];\n\
    ld.param.u64 %rd1, [param_bias];\n\
    ld.param.u32 %r0, [param_rows];\n\
    ld.param.u32 %r1, [param_cols];\n\
    ld.param.u32 %r2, [param_stride_row];\n\
    ld.param.u32 %r3, [param_stride_col];\n\
    ld.param.u32 %r4, [param_flags];\n\
    mov.u32 %r5, %ctaid.x;\n\
    mov.u32 %r6, %ntid.x;\n\
    mov.u32 %r7, %tid.x;\n\
    mad.lo.u32 %r8, %r5, %r6, %r7;\n\
    mov.u32 %r5, %ctaid.y;\n\
    mov.u32 %r6, %ntid.y;\n\
    mov.u32 %r7, %tid.y;\n\
    mad.lo.u32 %r9, %r5, %r6, %r7;\n\
    setp.ge.u32 %p0, %r8, %r0;\n\
    @%p0 bra DONE_EPI16;\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra DONE_EPI16;\n\
    mul.lo.u32 %r10, %r8, %r2;\n\
    mad.lo.u32 %r10, %r9, %r3, %r10;\n\
    cvt.u64.u32 %rd2, %r10;\n\
    shl.b64 %rd2, %rd2, 1;\n\
    add.u64 %rd3, %rd0, %rd2;\n\
    ld.global.u16 %h0, [%rd3];\n\
    cvt.f32.f16 %f0, %h0;\n\
    and.b32 %r11, %r4, 1;\n\
    setp.eq.u32 %p2, %r11, 0;\n\
    @%p2 bra SKIP_BIAS16_F32;\n\
    cvt.u64.u32 %rd4, %r8;\n\
    shl.b64 %rd4, %rd4, 2;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    ld.global.f32 %f1, [%rd5];\n\
    add.f32 %f0, %f0, %f1;\n\
SKIP_BIAS16_F32:\n\
    and.b32 %r11, %r4, 4;\n\
    setp.eq.u32 %p3, %r11, 0;\n\
    @%p3 bra SKIP_BIAS16_F16;\n\
    cvt.u64.u32 %rd4, %r8;\n\
    shl.b64 %rd4, %rd4, 1;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    ld.global.u16 %h1, [%rd5];\n\
    cvt.f32.f16 %f1, %h1;\n\
    add.f32 %f0, %f0, %f1;\n\
SKIP_BIAS16_F16:\n\
    and.b32 %r11, %r4, 2;\n\
    setp.eq.u32 %p4, %r11, 0;\n\
    @%p4 bra STORE_EPI16;\n\
    mov.f32 %f2, 0f00000000;\n\
    setp.lt.f32 %p5, %f0, %f2;\n\
    selp.f32 %f0, %f2, %f0, %p5;\n\
STORE_EPI16:\n\
    cvt.rn.f16.f32 %h2, %f0;\n\
    st.global.u16 [%rd3], %h2;\n\
DONE_EPI16:\n\
    ret;\n\
}\n";
        CString::new(src).unwrap_or_else(|_| CString::default())
    })
}
