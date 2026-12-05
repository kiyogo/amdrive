//! Built-in PTX 7.0 kernels compiled and executed on AMD Polaris (`gfx803`)
//! for `amdrive-cudnn` (`Activation`, `im2col`, `Pooling`, `BatchNormInference`,
//! `Softmax`, `4D NCHW<->NHWC reorder`, and `FP16 <-> FP32` conversion helpers).
//!
//! All control flow uses strictly structured PTX (`@%p bra L_FORWARD`,
//! loop-header backward `bra L_LOOP`, and loop-exit `@%p bra L_AFTER_LOOP`)
//! so `amdrive-ptx` compiles every kernel cleanly to both AMDGPU LLVM IR and SPIR-V 1.5.

use std::ffi::CString;
use std::sync::OnceLock;

static CUDNN_PTX: OnceLock<CString> = OnceLock::new();

pub(crate) fn cudnn_kernels_ptx() -> &'static CString {
    CUDNN_PTX.get_or_init(|| {
        let src = r#".version 7.0
.target sm_61
.address_size 64

// Convert FP16 array (u16) -> FP32 array (f32).
.visible .entry amdrive_cudnn_f16_to_f32(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_n
) {
    .reg .pred %p0;
    .reg .u32 %r<5>;
    .reg .u16 %h0;
    .reg .f32 %f0;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd0, [param_src];
    ld.param.u64 %rd1, [param_dst];
    ld.param.u32 %r0, [param_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE_F16_TO_F32;
    cvt.u64.u32 %rd2, %r4;
    shl.b64 %rd3, %rd2, 1;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.u16 %h0, [%rd4];
    cvt.f32.f16 %f0, %h0;
    shl.b64 %rd3, %rd2, 2;
    add.u64 %rd5, %rd1, %rd3;
    st.global.f32 [%rd5], %f0;
DONE_F16_TO_F32:
    ret;
}

// Convert FP32 array (f32) -> FP16 array (u16).
.visible .entry amdrive_cudnn_f32_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_n
) {
    .reg .pred %p0;
    .reg .u32 %r<5>;
    .reg .u16 %h0;
    .reg .f32 %f0;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd0, [param_src];
    ld.param.u64 %rd1, [param_dst];
    ld.param.u32 %r0, [param_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE_F32_TO_F16;
    cvt.u64.u32 %rd2, %r4;
    shl.b64 %rd3, %rd2, 2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    cvt.rn.f16.f32 %h0, %f0;
    shl.b64 %rd3, %rd2, 1;
    add.u64 %rd5, %rd1, %rd3;
    st.global.u16 [%rd5], %h0;
DONE_F32_TO_F16:
    ret;
}

// Reorder 4D tensor:
// dir=0: NCHW -> NHWC; dir=1: NHWC -> NCHW (element size 4 bytes / f32).
.visible .entry amdrive_cudnn_reorder_4d_f32(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_n,
    .param .u32 param_c,
    .param .u32 param_h,
    .param .u32 param_w,
    .param .u32 param_dir
) {
    .reg .pred %p<2>;
    .reg .u32 %r<18>;
    .reg .f32 %f0;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd0, [param_src];
    ld.param.u64 %rd1, [param_dst];
    ld.param.u32 %r0, [param_n];
    ld.param.u32 %r1, [param_c];
    ld.param.u32 %r2, [param_h];
    ld.param.u32 %r3, [param_w];
    ld.param.u32 %r4, [param_dir];
    mul.lo.u32 %r5, %r2, %r3;      // hw = H*W
    mul.lo.u32 %r6, %r1, %r5;      // chw = C*H*W
    mul.lo.u32 %r7, %r0, %r6;      // total = N*C*H*W
    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %ntid.x;
    mov.u32 %r10, %tid.x;
    mad.lo.u32 %r11, %r8, %r9, %r10; // nchw_idx
    setp.ge.u32 %p0, %r11, %r7;
    @%p0 bra DONE_REORDER;
    div.u32 %r8, %r11, %r6;        // n
    rem.u32 %r9, %r11, %r6;        // rem_c
    div.u32 %r10, %r9, %r5;        // c
    rem.u32 %r12, %r9, %r5;        // rem_hw
    div.u32 %r13, %r12, %r3;       // h
    rem.u32 %r14, %r12, %r3;       // w
    // Compute NHWC offset: ((n * H + h) * W + w) * C + c
    mad.lo.u32 %r15, %r8, %r2, %r13;
    mad.lo.u32 %r15, %r15, %r3, %r14;
    mad.lo.u32 %r15, %r15, %r1, %r10;
    setp.eq.u32 %p1, %r4, 0;
    // dir==0: src_idx=nchw_idx(r11), dst_idx=nhwc_idx(r15)
    // dir!=0: src_idx=nhwc_idx(r15), dst_idx=nchw_idx(r11)
    selp.u32 %r16, %r11, %r15, %p1;
    selp.u32 %r17, %r15, %r11, %p1;
    cvt.u64.u32 %rd2, %r16;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    cvt.u64.u32 %rd4, %r17;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    st.global.f32 [%rd5], %f0;
DONE_REORDER:
    ret;
}

// Elementwise activation forward (FP32) with alpha/beta scaling (beta==0 NaN-safe).
// mode: 0=SIGMOID, 1=RELU, 2=TANH, 3=CLIPPED_RELU, 4=ELU, 5=IDENTITY
.visible .entry amdrive_cudnn_activation_f32(
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_n,
    .param .u32 param_mode,
    .param .f32 param_alpha,
    .param .f32 param_beta,
    .param .f32 param_coef
) {
    .reg .pred %p<5>;
    .reg .u32 %r<6>;
    .reg .f32 %f<15>;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd0, [param_x];
    ld.param.u64 %rd1, [param_y];
    ld.param.u32 %r0, [param_n];
    ld.param.u32 %r1, [param_mode];
    ld.param.f32 %f0, [param_alpha];
    ld.param.f32 %f1, [param_beta];
    ld.param.f32 %f2, [param_coef];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE_ACT;
    cvt.u64.u32 %rd2, %r5;
    shl.b64 %rd3, %rd2, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f3, [%rd4];       // x
    mov.f32 %f4, %f3;                // default: IDENTITY (mode 5)

    // mode 0: SIGMOID
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra SKIP_SIGMOID;
    neg.f32 %f5, %f3;
    mul.f32 %f5, %f5, 0f3FB8AA3B;    // -x * log2(e)
    ex2.approx.f32 %f6, %f5;
    add.f32 %f6, %f6, 0f3F800000;
    rcp.approx.f32 %f4, %f6;
SKIP_SIGMOID:

    // mode 1: RELU
    setp.ne.u32 %p1, %r1, 1;
    @%p1 bra SKIP_RELU;
    mov.f32 %f5, 0f00000000;
    max.f32 %f4, %f3, %f5;
SKIP_RELU:

    // mode 2: TANH (clamp |x| >= 10 -> +-1 to prevent Inf/Inf=NaN)
    setp.ne.u32 %p1, %r1, 2;
    @%p1 bra SKIP_TANH;
    mul.f32 %f6, %f3, 0f40000000;
    mul.f32 %f6, %f6, 0f3FB8AA3B;
    ex2.approx.f32 %f7, %f6;
    sub.f32 %f8, %f7, 0f3F800000;
    add.f32 %f9, %f7, 0f3F800000;
    div.approx.f32 %f12, %f8, %f9;
    setp.ge.f32 %p2, %f3, 0f00000000;
    selp.f32 %f13, 0f3F800000, 0fBF800000, %p2;
    abs.f32 %f5, %f3;
    setp.ge.f32 %p3, %f5, 0f41200000;
    selp.f32 %f4, %f13, %f12, %p3;
SKIP_TANH:

    // mode 3: CLIPPED_RELU
    setp.ne.u32 %p1, %r1, 3;
    @%p1 bra SKIP_CLIPPED;
    mov.f32 %f5, 0f00000000;
    max.f32 %f6, %f3, %f5;
    min.f32 %f4, %f6, %f2;
SKIP_CLIPPED:

    // mode 4: ELU
    setp.ne.u32 %p1, %r1, 4;
    @%p1 bra SKIP_ELU;
    mul.f32 %f5, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f6, %f5;
    sub.f32 %f6, %f6, 0f3F800000;
    mul.f32 %f12, %f2, %f6;
    setp.ge.f32 %p2, %f3, 0f00000000;
    selp.f32 %f4, %f3, %f12, %p2;
SKIP_ELU:

    mul.f32 %f10, %f0, %f4;          // alpha * act(x)
    setp.eq.f32 %p4, %f1, 0f00000000;
    @%p4 bra ACT_STORE;
    ld.global.f32 %f11, [%rd5];
    fma.rn.f32 %f10, %f1, %f11, %f10;
ACT_STORE:
    st.global.f32 [%rd5], %f10;
DONE_ACT:
    ret;
}

// NCHW im2col for one image: col[(c*R*S + r*S + s) * (H_out*W_out) + (oh*W_out + ow)].
.visible .entry amdrive_cudnn_im2col_f32(
    .param .u64 param_im,
    .param .u64 param_col,
    .param .u32 param_c,
    .param .u32 param_h,
    .param .u32 param_w,
    .param .u32 param_r,
    .param .u32 param_s,
    .param .u32 param_pad_h,
    .param .u32 param_pad_w,
    .param .u32 param_stride_h,
    .param .u32 param_stride_w,
    .param .u32 param_dil_h,
    .param .u32 param_dil_w,
    .param .u32 param_hout,
    .param .u32 param_wout,
    .param .u32 param_flip_kernel
) {
    .reg .pred %p<6>;
    .reg .u32 %r<30>;
    .reg .s32 %rs<6>;
    .reg .f32 %f0;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd0, [param_im];
    ld.param.u64 %rd1, [param_col];
    ld.param.u32 %r0, [param_c];
    ld.param.u32 %r1, [param_h];
    ld.param.u32 %r2, [param_w];
    ld.param.u32 %r3, [param_r];
    ld.param.u32 %r4, [param_s];
    ld.param.u32 %r5, [param_pad_h];
    ld.param.u32 %r6, [param_pad_w];
    ld.param.u32 %r7, [param_stride_h];
    ld.param.u32 %r8, [param_stride_w];
    ld.param.u32 %r9, [param_dil_h];
    ld.param.u32 %r10, [param_dil_w];
    ld.param.u32 %r11, [param_hout];
    ld.param.u32 %r12, [param_wout];
    ld.param.u32 %r13, [param_flip_kernel];

    mul.lo.u32 %r14, %r3, %r4;       // rs = R * S
    mul.lo.u32 %r15, %r0, %r14;      // crs = C * R * S
    mul.lo.u32 %r16, %r11, %r12;     // hw_out = H_out * W_out
    mul.lo.u32 %r17, %r15, %r16;     // total = crs * hw_out

    mov.u32 %r18, %ctaid.x;
    mov.u32 %r19, %ntid.x;
    mov.u32 %r20, %tid.x;
    mad.lo.u32 %r21, %r18, %r19, %r20; // idx
    setp.ge.u32 %p0, %r21, %r17;
    @%p0 bra DONE_IM2COL;

    div.u32 %r22, %r21, %r16;        // k_row = c * R * S + r * S + s
    rem.u32 %r23, %r21, %r16;        // out_pos = oh * W_out + ow
    div.u32 %r24, %r22, %r14;        // c
    rem.u32 %r25, %r22, %r14;        // r * S + s
    div.u32 %r26, %r25, %r4;         // r
    rem.u32 %r27, %r25, %r4;         // s
    setp.eq.u32 %p1, %r13, 0;
    @%p1 bra NO_FLIP;
    sub.u32 %r26, %r3, %r26;
    sub.u32 %r26, %r26, 1;
    sub.u32 %r27, %r4, %r27;
    sub.u32 %r27, %r27, 1;
NO_FLIP:
    div.u32 %r18, %r23, %r12;        // oh
    rem.u32 %r19, %r23, %r12;        // ow

    // ih = oh * stride_h - pad_h + kr * dil_h
    mul.lo.u32 %r20, %r18, %r7;
    mul.lo.u32 %r25, %r26, %r9;
    add.u32 %r20, %r20, %r25;
    sub.s32 %rs0, %r20, %r5;         // ih

    // iw = ow * stride_w - pad_w + ks * dil_w
    mul.lo.u32 %r20, %r19, %r8;
    mul.lo.u32 %r25, %r27, %r10;
    add.u32 %r20, %r20, %r25;
    sub.s32 %rs1, %r20, %r6;         // iw

    // In-bounds flag %r28 = (0 <= ih < H) & (0 <= iw < W)
    mov.s32 %rs2, %r1;               // H
    mov.s32 %rs3, %r2;               // W
    setp.ge.s32 %p2, %rs0, 0;
    selp.u32 %r28, 1, 0, %p2;
    setp.lt.s32 %p2, %rs0, %rs2;
    selp.u32 %r29, 1, 0, %p2;
    and.b32 %r28, %r28, %r29;
    setp.ge.s32 %p2, %rs1, 0;
    selp.u32 %r29, 1, 0, %p2;
    and.b32 %r28, %r28, %r29;
    setp.lt.s32 %p2, %rs1, %rs3;
    selp.u32 %r29, 1, 0, %p2;
    and.b32 %r28, %r28, %r29;

    mov.f32 %f0, 0f00000000;
    setp.eq.u32 %p3, %r28, 0;
    @%p3 bra SKIP_IM_LOAD;
    mad.lo.u32 %r20, %r24, %r1, %rs0;
    mad.lo.u32 %r20, %r20, %r2, %rs1;
    cvt.u64.u32 %rd2, %r20;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
SKIP_IM_LOAD:
    cvt.u64.u32 %rd4, %r21;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    st.global.f32 [%rd5], %f0;
DONE_IM2COL:
    ret;
}

// 2D Pooling forward (NCHW, FP32) with alpha/beta scaling (beta==0 NaN-safe).
// mode: 0 = MAX, 1 = AVG_INCLUDE_PADDING, 2 = AVG_EXCLUDE_PADDING, 3 = MAX_DETERMINISTIC
.visible .entry amdrive_cudnn_pooling_f32(
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_n,
    .param .u32 param_c,
    .param .u32 param_h,
    .param .u32 param_w,
    .param .u32 param_hout,
    .param .u32 param_wout,
    .param .u32 param_kh,
    .param .u32 param_kw,
    .param .u32 param_pad_h,
    .param .u32 param_pad_w,
    .param .u32 param_stride_h,
    .param .u32 param_stride_w,
    .param .u32 param_mode,
    .param .f32 param_alpha,
    .param .f32 param_beta
) {
    .reg .pred %p<10>;
    .reg .u32 %r<28>;
    .reg .s32 %rs<10>;
    .reg .f32 %f<8>;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd0, [param_x];
    ld.param.u64 %rd1, [param_y];
    ld.param.u32 %r0, [param_n];
    ld.param.u32 %r1, [param_c];
    ld.param.u32 %r2, [param_h];
    ld.param.u32 %r3, [param_w];
    ld.param.u32 %r4, [param_hout];
    ld.param.u32 %r5, [param_wout];
    ld.param.u32 %r6, [param_kh];
    ld.param.u32 %r7, [param_kw];
    ld.param.u32 %r8, [param_pad_h];
    ld.param.u32 %r9, [param_pad_w];
    ld.param.u32 %r10, [param_stride_h];
    ld.param.u32 %r11, [param_stride_w];
    ld.param.u32 %r12, [param_mode];
    ld.param.f32 %f0, [param_alpha];
    ld.param.f32 %f1, [param_beta];

    mul.lo.u32 %r13, %r4, %r5;       // hw_out
    mul.lo.u32 %r14, %r1, %r13;      // chw_out
    mul.lo.u32 %r15, %r0, %r14;      // total_out

    mov.u32 %r16, %ctaid.x;
    mov.u32 %r17, %ntid.x;
    mov.u32 %r18, %tid.x;
    mad.lo.u32 %r19, %r16, %r17, %r18; // idx
    setp.ge.u32 %p0, %r19, %r15;
    @%p0 bra DONE_POOL;

    div.u32 %r20, %r19, %r14;        // n
    rem.u32 %r21, %r19, %r14;
    div.u32 %r22, %r21, %r13;        // c
    rem.u32 %r23, %r21, %r13;
    div.u32 %r24, %r23, %r5;         // oh
    rem.u32 %r25, %r23, %r5;         // ow

    mad.lo.u32 %r16, %r20, %r1, %r22;
    mul.lo.u32 %r17, %r2, %r3;
    mul.lo.u32 %r16, %r16, %r17;     // base_elem

    // is_max = (mode == 0 || mode == 3)
    setp.eq.u32 %p1, %r12, 0;
    setp.eq.u32 %p2, %r12, 3;
    selp.u32 %r17, 1, 0, %p1;
    selp.u32 %r20, 1, 0, %p2;
    or.b32 %r17, %r17, %r20;
    setp.ne.u32 %p1, %r17, 0;

    mov.s32 %rs6, 0;                 // valid_count
    mov.u32 %r17, 0;                 // has_valid (0/1)
    mov.f32 %f2, 0f00000000;         // sum or max_acc
    mov.u32 %r20, 0;                 // ky = 0
LOOP_KY:
    setp.ge.u32 %p3, %r20, %r6;
    @%p3 bra POOL_REDUCE;
    mul.lo.u32 %r21, %r24, %r10;
    add.u32 %r21, %r21, %r20;
    sub.s32 %rs0, %r21, %r8;         // ih
    setp.ge.s32 %p4, %rs0, 0;
    selp.u32 %r26, 1, 0, %p4;
    mov.s32 %rs2, %r2;
    setp.lt.s32 %p4, %rs0, %rs2;
    selp.u32 %r27, 1, 0, %p4;
    and.b32 %r26, %r26, %r27;
    setp.eq.u32 %p4, %r26, 0;
    @%p4 bra NEXT_KY;

    mov.u32 %r22, 0;                 // kx = 0
LOOP_KX:
    setp.ge.u32 %p3, %r22, %r7;
    @%p3 bra NEXT_KY;
    mul.lo.u32 %r23, %r25, %r11;
    add.u32 %r23, %r23, %r22;
    sub.s32 %rs1, %r23, %r9;         // iw
    setp.ge.s32 %p4, %rs1, 0;
    selp.u32 %r26, 1, 0, %p4;
    mov.s32 %rs3, %r3;
    setp.lt.s32 %p4, %rs1, %rs3;
    selp.u32 %r27, 1, 0, %p4;
    and.b32 %r26, %r26, %r27;
    setp.eq.u32 %p4, %r26, 0;
    @%p4 bra NEXT_KX;

    mad.lo.u32 %r23, %rs0, %r3, %rs1;
    add.u32 %r23, %r16, %r23;
    cvt.u64.u32 %rd2, %r23;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f3, [%rd3];
    add.s32 %rs6, %rs6, 1;

    setp.eq.u32 %p5, %r17, 0;
    max.f32 %f4, %f2, %f3;
    selp.f32 %f4, %f3, %f4, %p5;     // max candidate
    add.f32 %f5, %f2, %f3;           // sum candidate
    selp.f32 %f2, %f4, %f5, %p1;
    mov.u32 %r17, 1;
NEXT_KX:
    add.u32 %r22, %r22, 1;
    bra LOOP_KX;
NEXT_KY:
    add.u32 %r20, %r20, 1;
    bra LOOP_KY;

POOL_REDUCE:
    // Compute average denominator: kh*kw for INCLUDE_PADDING (mode==1), else max(valid_count, 1)
    mul.lo.u32 %r20, %r6, %r7;
    cvt.rn.f32.u32 %f4, %r20;
    mov.s32 %rs4, 1;
    max.s32 %rs5, %rs6, %rs4;
    cvt.rn.f32.s32 %f5, %rs5;
    setp.eq.u32 %p6, %r12, 1;
    selp.f32 %f4, %f4, %f5, %p6;
    div.rn.f32 %f6, %f2, %f4;        // avg result
    // If valid_count <= 0, avg is 0.0
    setp.le.s32 %p7, %rs6, 0;
    selp.f32 %f6, 0f00000000, %f6, %p7;
    // Choose max (%f2) vs avg (%f6)
    selp.f32 %f7, %f2, %f6, %p1;
    // If !has_valid, output 0.0
    setp.eq.u32 %p8, %r17, 0;
    selp.f32 %f7, 0f00000000, %f7, %p8;

    mul.f32 %f5, %f0, %f7;
    cvt.u64.u32 %rd4, %r19;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    setp.eq.f32 %p9, %f1, 0f00000000;
    @%p9 bra POOL_STORE;
    ld.global.f32 %f6, [%rd5];
    fma.rn.f32 %f5, %f1, %f6, %f5;
POOL_STORE:
    st.global.f32 [%rd5], %f5;
DONE_POOL:
    ret;
}

// BatchNorm inference forward (NCHW, FP32):
// mode=0: PER_ACTIVATION (param index = c*H*W + hw), mode=1/2: SPATIAL (param index = c).
// y = alpha * (scale * (x - mean) / sqrt(var + eps) + bias) + beta * y
.visible .entry amdrive_cudnn_batchnorm_infer_f32(
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u64 param_scale,
    .param .u64 param_bias,
    .param .u64 param_mean,
    .param .u64 param_var,
    .param .u32 param_n,
    .param .u32 param_c,
    .param .u32 param_hw,
    .param .u32 param_spatial,
    .param .f32 param_eps,
    .param .f32 param_alpha,
    .param .f32 param_beta
) {
    .reg .pred %p<3>;
    .reg .u32 %r<14>;
    .reg .f32 %f<14>;
    .reg .u64 %rd<12>;
    ld.param.u64 %rd0, [param_x];
    ld.param.u64 %rd1, [param_y];
    ld.param.u64 %rd2, [param_scale];
    ld.param.u64 %rd3, [param_bias];
    ld.param.u64 %rd4, [param_mean];
    ld.param.u64 %rd5, [param_var];
    ld.param.u32 %r0, [param_n];
    ld.param.u32 %r1, [param_c];
    ld.param.u32 %r2, [param_hw];
    ld.param.u32 %r3, [param_spatial];
    ld.param.f32 %f0, [param_eps];
    ld.param.f32 %f1, [param_alpha];
    ld.param.f32 %f2, [param_beta];

    mul.lo.u32 %r4, %r1, %r2;        // chw
    mul.lo.u32 %r5, %r0, %r4;        // total
    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ntid.x;
    mov.u32 %r8, %tid.x;
    mad.lo.u32 %r9, %r6, %r7, %r8;   // idx
    setp.ge.u32 %p0, %r9, %r5;
    @%p0 bra DONE_BN;

    rem.u32 %r10, %r9, %r4;          // c * hw + hw_pos
    div.u32 %r11, %r10, %r2;         // c
    setp.ne.u32 %p1, %r3, 0;
    selp.u32 %r12, %r11, %r10, %p1;  // p_idx

    cvt.u64.u32 %rd6, %r9;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    ld.global.f32 %f3, [%rd7];       // x

    cvt.u64.u32 %rd9, %r12;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f4, [%rd10];      // scale
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f5, [%rd10];      // bias
    add.u64 %rd10, %rd4, %rd9;
    ld.global.f32 %f6, [%rd10];      // mean
    add.u64 %rd10, %rd5, %rd9;
    ld.global.f32 %f7, [%rd10];      // var

    sub.f32 %f8, %f3, %f6;           // x - mean
    add.f32 %f9, %f7, %f0;           // var + eps
    rsqrt.approx.f32 %f10, %f9;      // inv_std
    mul.f32 %f11, %f8, %f10;
    fma.rn.f32 %f11, %f4, %f11, %f5; // out = scale * norm + bias
    mul.f32 %f12, %f1, %f11;         // alpha * out

    setp.eq.f32 %p2, %f2, 0f00000000;
    @%p2 bra BN_STORE;
    ld.global.f32 %f13, [%rd8];
    fma.rn.f32 %f12, %f2, %f13, %f12;
BN_STORE:
    st.global.f32 [%rd8], %f12;
DONE_BN:
    ret;
}

// Softmax forward (NCHW, FP32), one thread per slice:
// mode=0 (INSTANCE): N slices, each slice reduces over C*H*W contiguous elements (stride=1).
// mode=1 (CHANNEL): N*H*W slices, each slice reduces over C elements with stride=H*W.
// algo: 0=FAST (unshifted exp), 1=ACCURATE (max-shifted exp), 2=LOG (max-shifted log-softmax).
.visible .entry amdrive_cudnn_softmax_f32(
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_n,
    .param .u32 param_c,
    .param .u32 param_hw,
    .param .u32 param_mode,
    .param .u32 param_algo,
    .param .f32 param_alpha,
    .param .f32 param_beta
) {
    .reg .pred %p<6>;
    .reg .u32 %r<19>;
    .reg .f32 %f<14>;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd0, [param_x];
    ld.param.u64 %rd1, [param_y];
    ld.param.u32 %r0, [param_n];
    ld.param.u32 %r1, [param_c];
    ld.param.u32 %r2, [param_hw];
    ld.param.u32 %r3, [param_mode];
    ld.param.u32 %r4, [param_algo];
    ld.param.f32 %f0, [param_alpha];
    ld.param.f32 %f1, [param_beta];

    mul.lo.u32 %r5, %r1, %r2;        // chw
    setp.eq.u32 %p0, %r3, 0;         // INSTANCE?
    mul.lo.u32 %r16, %r0, %r2;       // N * HW
    selp.u32 %r6, %r0, %r16, %p0;    // num_slices
    selp.u32 %r7, %r5, %r1, %p0;     // slice_len
    selp.u32 %r8, 1, %r2, %p0;       // elem_stride

    mov.u32 %r9, %ctaid.x;
    mov.u32 %r10, %ntid.x;
    mov.u32 %r11, %tid.x;
    mad.lo.u32 %r12, %r9, %r10, %r11; // slice_id
    setp.ge.u32 %p1, %r12, %r6;
    @%p1 bra DONE_SM;
    setp.eq.u32 %p1, %r7, 0;
    @%p1 bra DONE_SM;

    // base_idx: INSTANCE -> slice_id * CHW; CHANNEL -> (slice_id / HW) * CHW + (slice_id % HW)
    div.u32 %r16, %r12, %r2;
    rem.u32 %r17, %r12, %r2;
    mad.lo.u32 %r16, %r16, %r5, %r17;
    mul.lo.u32 %r18, %r12, %r5;
    selp.u32 %r13, %r18, %r16, %p0;

    // For algo==0 (FAST), max_val = 0.0; else max over slice.
    mov.f32 %f2, 0f00000000;
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra SM_SUM_EXP;
    cvt.u64.u32 %rd2, %r13;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f2, [%rd3];
    mov.u32 %r14, 1;
SM_MAX_LOOP:
    setp.ge.u32 %p3, %r14, %r7;
    @%p3 bra SM_SUM_EXP;
    mad.lo.u32 %r15, %r14, %r8, %r13;
    cvt.u64.u32 %rd2, %r15;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f3, [%rd3];
    max.f32 %f2, %f2, %f3;
    add.u32 %r14, %r14, 1;
    bra SM_MAX_LOOP;

SM_SUM_EXP:
    mov.f32 %f4, 0f00000000;         // sum_exp = 0
    mov.u32 %r14, 0;
SM_SUM_LOOP:
    setp.ge.u32 %p3, %r14, %r7;
    @%p3 bra SM_NORM_PREP;
    mad.lo.u32 %r15, %r14, %r8, %r13;
    cvt.u64.u32 %rd2, %r15;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f3, [%rd3];
    sub.f32 %f5, %f3, %f2;
    mul.f32 %f5, %f5, 0f3FB8AA3B;     // * log2(e)
    ex2.approx.f32 %f6, %f5;
    add.f32 %f4, %f4, %f6;
    add.u32 %r14, %r14, 1;
    bra SM_SUM_LOOP;

SM_NORM_PREP:
    setp.eq.u32 %p4, %r4, 2;         // LOG softmax?
    rcp.approx.f32 %f12, %f4;        // inv_sum = 1 / sum_exp
    lg2.approx.f32 %f13, %f4;
    mul.f32 %f13, %f13, 0f3F317218;    // log(sum_exp) = log2(sum_exp) * ln(2)
    add.f32 %f13, %f2, %f13;         // max_val + log(sum_exp)
    selp.f32 %f7, %f13, %f12, %p4;

    mov.u32 %r14, 0;
SM_WRITE_LOOP:
    setp.ge.u32 %p3, %r14, %r7;
    @%p3 bra DONE_SM;
    mad.lo.u32 %r15, %r14, %r8, %r13;
    cvt.u64.u32 %rd2, %r15;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f3, [%rd3];
    sub.f32 %f5, %f3, %f2;
    mul.f32 %f5, %f5, 0f3FB8AA3B;
    ex2.approx.f32 %f6, %f5;
    mul.f32 %f12, %f6, %f7;          // exp(x - max) / sum_exp
    sub.f32 %f13, %f3, %f7;          // x - max - log(sum_exp)
    selp.f32 %f8, %f13, %f12, %p4;
    mul.f32 %f9, %f0, %f8;
    setp.eq.f32 %p5, %f1, 0f00000000;
    @%p5 bra SM_STORE;
    ld.global.f32 %f10, [%rd4];
    fma.rn.f32 %f9, %f1, %f10, %f9;
SM_STORE:
    st.global.f32 [%rd4], %f9;
    add.u32 %r14, %r14, 1;
    bra SM_WRITE_LOOP;

DONE_SM:
    ret;
}
"#;
        CString::new(src).unwrap_or_else(|_| CString::default())
    })
}
