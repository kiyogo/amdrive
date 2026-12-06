//! Live RX 590 GME (`gfx803`, RADV Wave64) differential verification for Phase III §§2 & 3:
//! - Virtual Warp-32 partitioning over Wave64 (lanes 0..31 isolated from 32..63)
//! - `shfl.sync.{idx,up,down,bfly}.b32` with `d|p` predicate outputs, clamp/segmask `c`,
//!   full/partial masks, `.f32` values, workgroup sizes 17/32/33/48/64/65/96/128,
//!   and divergent control flow
//! - `vote.sync.{ballot,any,all,uni}` (plus `vote.{ballot,any,all}.sync` aliases),
//!   `activemask.b32`, `bar.warp.sync`, `%laneid`, `%lanemask_{eq,lt,le,gt,ge}`
//! - All 4 `dp4a.{s32,u32}.{s32,u32}` variants with signed/unsigned byte boundaries & i32 overflow wrap

use amdrive_cuda::abi::*;
use amdrive_cuda::*;
use std::ffi::c_void;
use std::ptr;

const WARP32_DP4A_PTX: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_61\n",
    ".address_size 64\n",
    "\n",
    "// 1. Special registers: %laneid and all 5 %lanemask_* masks (6 u32 outputs per thread)\n",
    ".visible .entry lane_specials_kernel(\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<10>;\n",
    "    .reg .u64 %rd<4>;\n",
    "    ld.param.u64 %rd1, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r2, %r1;\n",
    "    @%p1 bra L_LANE_END;\n",
    "    mul.wide.u32 %rd2, %r2, 24;\n",
    "    add.s64 %rd3, %rd1, %rd2;\n",
    "    mov.u32 %r5, %laneid;\n",
    "    mov.u32 %r6, %lanemask_eq;\n",
    "    mov.u32 %r7, %lanemask_lt;\n",
    "    mov.u32 %r8, %lanemask_le;\n",
    "    mov.u32 %r9, %lanemask_gt;\n",
    "    st.global.u32 [%rd3+0], %r5;\n",
    "    st.global.u32 [%rd3+4], %r6;\n",
    "    st.global.u32 [%rd3+8], %r7;\n",
    "    st.global.u32 [%rd3+12], %r8;\n",
    "    st.global.u32 [%rd3+16], %r9;\n",
    "    mov.u32 %r5, %lanemask_ge;\n",
    "    st.global.u32 [%rd3+20], %r5;\n",
    "L_LANE_END:\n",
    "    ret;\n",
    "}\n",
    "\n",
    "// 2. All 4 shfl.sync modes + predicate dst d|p + clamp/segmask c + membermask + float shfl\n",
    ".visible .entry shfl_all_modes_kernel(\n",
    "    .param .u64 p_in,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_delta,\n",
    "    .param .u32 p_c,\n",
    "    .param .u32 p_mask,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .u32 %r<16>;\n",
    "    .reg .f32 %f<3>;\n",
    "    .reg .u64 %rd<5>;\n",
    "    ld.param.u64 %rd1, [p_in];\n",
    "    ld.param.u64 %rd2, [p_out];\n",
    "    ld.param.u32 %r1, [p_delta];\n",
    "    ld.param.u32 %r2, [p_c];\n",
    "    ld.param.u32 %r3, [p_mask];\n",
    "    ld.param.u32 %r4, [p_n];\n",
    "    mov.u32 %r5, %ctaid.x;\n",
    "    mov.u32 %r6, %ntid.x;\n",
    "    mov.u32 %r7, %tid.x;\n",
    "    mad.lo.u32 %r5, %r5, %r6, %r7;\n",
    "    setp.ge.u32 %p0, %r5, %r4;\n",
    "    @%p0 bra L_SHFL_END;\n",
    "    mul.wide.u32 %rd3, %r5, 4;\n",
    "    add.s64 %rd3, %rd1, %rd3;\n",
    "    ld.global.u32 %r8, [%rd3];\n",
    "    // 8 u32 outputs per thread: [idx_v, idx_p, up_v, up_p, down_v, down_p, bfly_v, bfly_p]\n",
    "    shfl.sync.idx.b32  %r9|%p1,  %r8, %r1, %r2, %r3;\n",
    "    shfl.sync.up.b32   %r10|%p2, %r8, %r1, %r2, %r3;\n",
    "    shfl.sync.down.b32 %r11|%p3, %r8, %r1, %r2, %r3;\n",
    "    shfl.sync.bfly.b32 %r12|%p4, %r8, %r1, %r2, %r3;\n",
    "    bar.warp.sync %r3;\n",
    "    mul.wide.u32 %rd4, %r5, 32;\n",
    "    add.s64 %rd4, %rd2, %rd4;\n",
    "    st.global.u32 [%rd4+0],  %r9;\n",
    "    selp.u32 %r13, 1, 0, %p1;\n",
    "    st.global.u32 [%rd4+4],  %r13;\n",
    "    st.global.u32 [%rd4+8],  %r10;\n",
    "    selp.u32 %r13, 1, 0, %p2;\n",
    "    st.global.u32 [%rd4+12], %r13;\n",
    "    st.global.u32 [%rd4+16], %r11;\n",
    "    selp.u32 %r13, 1, 0, %p3;\n",
    "    st.global.u32 [%rd4+20], %r13;\n",
    "    st.global.u32 [%rd4+24], %r12;\n",
    "    selp.u32 %r13, 1, 0, %p4;\n",
    "    st.global.u32 [%rd4+28], %r13;\n",
    "L_SHFL_END:\n",
    "    ret;\n",
    "}\n",
    "\n",
    "// 3. Vote & activemask across partial warps + membermask + canonical/alias modifiers\n",
    ".visible .entry vote_active_kernel(\n",
    "    .param .u64 p_pred_in,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_mask,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<8>;\n",
    "    .reg .u32 %r<14>;\n",
    "    .reg .u64 %rd<5>;\n",
    "    ld.param.u64 %rd1, [p_pred_in];\n",
    "    ld.param.u64 %rd2, [p_out];\n",
    "    ld.param.u32 %r1, [p_mask];\n",
    "    ld.param.u32 %r2, [p_n];\n",
    "    mov.u32 %r3, %ctaid.x;\n",
    "    mov.u32 %r4, %ntid.x;\n",
    "    mov.u32 %r5, %tid.x;\n",
    "    mad.lo.u32 %r3, %r3, %r4, %r5;\n",
    "    setp.ge.u32 %p0, %r3, %r2;\n",
    "    @%p0 bra L_VOTE_END;\n",
    "    mul.wide.u32 %rd3, %r3, 4;\n",
    "    add.s64 %rd3, %rd1, %rd3;\n",
    "    ld.global.u32 %r6, [%rd3];\n",
    "    setp.ne.u32 %p1, %r6, 0;\n",
    "    activemask.b32 %r7;\n",
    "    vote.sync.ballot.b32 %r8, %p1, %r1;\n",
    "    vote.ballot.sync.b32 %r9, !%p1, %r1;\n",
    "    vote.sync.any.pred %p2, %p1, %r1;\n",
    "    vote.all.sync %p3, %p1, %r1;\n",
    "    vote.sync.uni.pred %p4, %p1, %r1;\n",
    "    vote.any.sync %p5, !%p1, %r1;\n",
    "    mul.wide.u32 %rd4, %r3, 28;\n",
    "    add.s64 %rd4, %rd2, %rd4;\n",
    "    st.global.u32 [%rd4+0],  %r7;\n",
    "    st.global.u32 [%rd4+4],  %r8;\n",
    "    st.global.u32 [%rd4+8],  %r9;\n",
    "    selp.u32 %r10, 1, 0, %p2;\n",
    "    st.global.u32 [%rd4+12], %r10;\n",
    "    selp.u32 %r10, 1, 0, %p3;\n",
    "    st.global.u32 [%rd4+16], %r10;\n",
    "    selp.u32 %r10, 1, 0, %p4;\n",
    "    st.global.u32 [%rd4+20], %r10;\n",
    "    selp.u32 %r10, 1, 0, %p5;\n",
    "    st.global.u32 [%rd4+24], %r10;\n",
    "L_VOTE_END:\n",
    "    ret;\n",
    "}\n",
    "\n",
    "// 4. Divergent control-flow warp-32 test: branch A (lane < 16) + branch B (tid & 1)\n",
    "// Verifies zero barrier deadlock and exact divergent active/vote/shfl behavior!\n",
    ".visible .entry divergent_warp32_kernel(\n",
    "    .param .u64 p_in,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<5>;\n",
    "    .reg .u32 %r<15>;\n",
    "    .reg .u64 %rd<5>;\n",
    "    ld.param.u64 %rd1, [p_in];\n",
    "    ld.param.u64 %rd2, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p0, %r2, %r1;\n",
    "    @%p0 bra L_DIV_END;\n",
    "    mul.wide.u32 %rd3, %r2, 4;\n",
    "    add.s64 %rd3, %rd1, %rd3;\n",
    "    ld.global.u32 %r5, [%rd3];\n",
    "    mov.u32 %r6, %laneid;\n",
    "    // Defaults for inactive lanes\n",
    "    mov.u32 %r7, 0;\n",  // active_half
    "    mov.u32 %r8, 0;\n",  // shfl_bfly_1_half
    "    mov.u32 %r9, 0;\n",  // active_odd
    "    mov.u32 %r10, 0;\n", // ballot_odd
    "    // Divergent branch 1: if (lane < 16)\n",
    "    setp.lt.u32 %p1, %r6, 16;\n",
    "    @!%p1 bra L_AFTER_HALF;\n",
    "    activemask.b32 %r7;\n",
    "    shfl.sync.bfly.b32 %r8, %r5, 1, 15, 0x0000ffff;\n",
    "    bar.warp.sync 0x0000ffff;\n",
    "L_AFTER_HALF:\n",
    "    // Divergent branch 2: if (tid & 1)\n",
    "    and.b32 %r11, %r2, 1;\n",
    "    setp.ne.u32 %p2, %r11, 0;\n",
    "    @!%p2 bra L_AFTER_ODD;\n",
    "    activemask.b32 %r9;\n",
    "    setp.gt.u32 %p3, %r6, 10;\n",
    "    vote.sync.ballot.b32 %r10, %p3, 0xffffffff;\n",
    "L_AFTER_ODD:\n",
    "    mul.wide.u32 %rd4, %r2, 16;\n",
    "    add.s64 %rd4, %rd2, %rd4;\n",
    "    st.global.u32 [%rd4+0],  %r7;\n",
    "    st.global.u32 [%rd4+4],  %r8;\n",
    "    st.global.u32 [%rd4+8],  %r9;\n",
    "    st.global.u32 [%rd4+12], %r10;\n",
    "L_DIV_END:\n",
    "    ret;\n",
    "}\n",
    "\n",
    "// 5. Float shuffle + warp reduction sum helper inside .func\n",
    ".func (.reg .f32 %fsum) warp_reduce_sum_f32(.reg .f32 %fx) {\n",
    "    .reg .f32 %ftmp;\n",
    "    shfl.sync.bfly.b32 %ftmp, %fx, 16, 31, 0xffffffff;\n",
    "    add.f32 %fx, %fx, %ftmp;\n",
    "    shfl.sync.bfly.b32 %ftmp, %fx, 8, 31, 0xffffffff;\n",
    "    add.f32 %fx, %fx, %ftmp;\n",
    "    shfl.sync.bfly.b32 %ftmp, %fx, 4, 31, 0xffffffff;\n",
    "    add.f32 %fx, %fx, %ftmp;\n",
    "    shfl.sync.bfly.b32 %ftmp, %fx, 2, 31, 0xffffffff;\n",
    "    add.f32 %fx, %fx, %ftmp;\n",
    "    shfl.sync.bfly.b32 %ftmp, %fx, 1, 31, 0xffffffff;\n",
    "    add.f32 %fsum, %fx, %ftmp;\n",
    "    ret;\n",
    "}\n",
    "\n",
    ".visible .entry warp_reduce_f32_kernel(\n",
    "    .param .u64 p_in,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<6>;\n",
    "    .reg .f32 %f<3>;\n",
    "    .reg .u64 %rd<5>;\n",
    "    ld.param.u64 %rd1, [p_in];\n",
    "    ld.param.u64 %rd2, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r2, %r1;\n",
    "    @%p1 bra L_WR_END;\n",
    "    mul.wide.u32 %rd3, %r2, 4;\n",
    "    add.s64 %rd3, %rd1, %rd3;\n",
    "    add.s64 %rd4, %rd2, %rd3;\n",
    "    sub.s64 %rd4, %rd4, %rd1;\n",
    "    ld.global.f32 %f1, [%rd3];\n",
    "    call (%f2), warp_reduce_sum_f32, (%f1);\n",
    "    st.global.f32 [%rd4], %f2;\n",
    "L_WR_END:\n",
    "    ret;\n",
    "}\n",
    "\n",
    "// 6. All 4 DP4A variants (4 outputs per thread: s32.s32, u32.u32, s32.u32, u32.s32)\n",
    ".visible .entry dp4a_4variants_kernel(\n",
    "    .param .u64 p_a,\n",
    "    .param .u64 p_b,\n",
    "    .param .u64 p_c,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<10>;\n",
    "    .reg .u64 %rd<9>;\n",
    "    ld.param.u64 %rd1, [p_a];\n",
    "    ld.param.u64 %rd2, [p_b];\n",
    "    ld.param.u64 %rd3, [p_c];\n",
    "    ld.param.u64 %rd4, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r2, %r1;\n",
    "    @%p1 bra L_DP4A_END;\n",
    "    mul.wide.u32 %rd5, %r2, 4;\n",
    "    add.s64 %rd6, %rd1, %rd5;\n",
    "    add.s64 %rd7, %rd2, %rd5;\n",
    "    add.s64 %rd8, %rd3, %rd5;\n",
    "    ld.global.u32 %r3, [%rd6];\n",
    "    ld.global.u32 %r4, [%rd7];\n",
    "    ld.global.u32 %r5, [%rd8];\n",
    "    dp4a.s32.s32 %r6, %r3, %r4, %r5;\n",
    "    dp4a.u32.u32 %r7, %r3, %r4, %r5;\n",
    "    dp4a.s32.u32 %r8, %r3, %r4, %r5;\n",
    "    dp4a.u32.s32 %r9, %r3, %r4, %r5;\n",
    "    mul.wide.u32 %rd5, %r2, 16;\n",
    "    add.s64 %rd8, %rd4, %rd5;\n",
    "    st.global.u32 [%rd8+0],  %r6;\n",
    "    st.global.u32 [%rd8+4],  %r7;\n",
    "    st.global.u32 [%rd8+8],  %r8;\n",
    "    st.global.u32 [%rd8+12], %r9;\n",
    "L_DP4A_END:\n",
    "    ret;\n",
    "}\n",
    "\n",
    "// 7. 2D blockDim [16,4,1] + predicated @%p shfl/vote + exit\n",
    ".visible .entry lane_2d_kernel(\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<10>;\n",
    "    .reg .u64 %rd<4>;\n",
    "    ld.param.u64 %rd1, [p_out];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %tid.x;\n",
    "    mov.u32 %r3, %tid.y;\n",
    "    mov.u32 %r4, %ntid.x;\n",
    "    mad.lo.u32 %r5, %r3, %r4, %r2;\n",
    "    setp.ge.u32 %p0, %r5, %r1;\n",
    "    @%p0 bra L_2D_END;\n",
    "    mov.u32 %r6, %laneid;\n",
    "    shfl.sync.bfly.b32 %r7, %r5, 1, 31, 0xffffffff;\n",
    "    setp.lt.u32 %p1, %r6, 16;\n",
    "    mov.u32 %r8, 999;\n",
    "    @%p1 shfl.sync.idx.b32 %r8, %r5, 0, 15, 0x0000ffff;\n",
    "    mov.u32 %r9, 0;\n",
    "    @%p1 vote.sync.ballot.b32 %r9, %p1, 0xffffffff;\n",
    "    mul.wide.u32 %rd2, %r5, 16;\n",
    "    add.s64 %rd3, %rd1, %rd2;\n",
    "    st.global.u32 [%rd3+0], %r6;\n",
    "    st.global.u32 [%rd3+4], %r7;\n",
    "    st.global.u32 [%rd3+8], %r8;\n",
    "    st.global.u32 [%rd3+12], %r9;\n",
    "L_2D_END:\n",
    "    exit;\n",
    "}\n",
    "\n",
    "// 8. Bit-ops: popc.{b32,b64}, clz.{b32,b64}, brev.{b32,b64}, bfe.{u32,s32,u64,s64}, bfi.{b32,b64}, prmt.b32\n",
    ".visible .entry bitops_verify_kernel(\n",
    "    .param .u64 p_a64,\n",
    "    .param .u64 p_b64,\n",
    "    .param .u64 p_pos,\n",
    "    .param .u64 p_len,\n",
    "    .param .u64 p_sel,\n",
    "    .param .u64 p_out32,\n",
    "    .param .u64 p_out64,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<16>;\n",
    "    .reg .u64 %rd<16>;\n",
    "    ld.param.u64 %rd1, [p_a64];\n",
    "    ld.param.u64 %rd2, [p_b64];\n",
    "    ld.param.u64 %rd3, [p_pos];\n",
    "    ld.param.u64 %rd4, [p_len];\n",
    "    ld.param.u64 %rd5, [p_sel];\n",
    "    ld.param.u64 %rd6, [p_out32];\n",
    "    ld.param.u64 %rd7, [p_out64];\n",
    "    ld.param.u32 %r1, [p_n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n",
    "    setp.ge.u32 %p1, %r2, %r1;\n",
    "    @%p1 bra L_BIT_END;\n",
    "    mul.wide.u32 %rd8, %r2, 8;\n",
    "    mul.wide.u32 %rd9, %r2, 4;\n",
    "    add.s64 %rd10, %rd1, %rd8;\n",
    "    add.s64 %rd11, %rd2, %rd8;\n",
    "    ld.global.u64 %rd12, [%rd10];\n",
    "    ld.global.u64 %rd13, [%rd11];\n",
    "    add.s64 %rd10, %rd3, %rd9;\n",
    "    add.s64 %rd11, %rd4, %rd9;\n",
    "    ld.global.u32 %r5, [%rd10];\n",
    "    ld.global.u32 %r6, [%rd11];\n",
    "    add.s64 %rd10, %rd5, %rd9;\n",
    "    ld.global.u32 %r7, [%rd10];\n",
    "    cvt.u32.u64 %r8, %rd12;\n",
    "    cvt.u32.u64 %r9, %rd13;\n",
    "    popc.b32 %r10, %r8;\n",
    "    popc.b64 %r11, %rd12;\n",
    "    clz.b32 %r12, %r8;\n",
    "    clz.b64 %r13, %rd12;\n",
    "    brev.b32 %r14, %r8;\n",
    "    bfe.u32 %r15, %r8, %r5, %r6;\n",
    "    mul.wide.u32 %rd10, %r2, 36;\n",
    "    add.s64 %rd10, %rd6, %rd10;\n",
    "    st.global.u32 [%rd10+0],  %r10;\n",
    "    st.global.u32 [%rd10+4],  %r11;\n",
    "    st.global.u32 [%rd10+8],  %r12;\n",
    "    st.global.u32 [%rd10+12], %r13;\n",
    "    st.global.u32 [%rd10+16], %r14;\n",
    "    st.global.u32 [%rd10+20], %r15;\n",
    "    bfe.s32 %r15, %r8, %r5, %r6;\n",
    "    st.global.u32 [%rd10+24], %r15;\n",
    "    bfi.b32 %r15, %r8, %r9, %r5, %r6;\n",
    "    st.global.u32 [%rd10+28], %r15;\n",
    "    prmt.b32 %r15, %r8, %r9, %r7;\n",
    "    st.global.u32 [%rd10+32], %r15;\n",
    "    mul.wide.u32 %rd11, %r2, 32;\n",
    "    add.s64 %rd11, %rd7, %rd11;\n",
    "    brev.b64 %rd14, %rd12;\n",
    "    st.global.u64 [%rd11+0], %rd14;\n",
    "    bfe.u64 %rd14, %rd12, %r5, %r6;\n",
    "    st.global.u64 [%rd11+8], %rd14;\n",
    "    bfe.s64 %rd14, %rd12, %r5, %r6;\n",
    "    st.global.u64 [%rd11+16], %rd14;\n",
    "    bfi.b64 %rd14, %rd12, %rd13, %r5, %r6;\n",
    "    st.global.u64 [%rd11+24], %rd14;\n",
    "L_BIT_END:\n",
    "    exit;\n",
    "}\n\0"
)
.as_bytes();

fn cpu_shfl_step(warp_vals: &[u32; 32], lane: u32, b: u32, c: u32, mode: &str) -> (u32, u32) {
    let bval = b & 31;
    let cval = c & 31;
    let segmask = (c >> 8) & 31;
    let inv_seg = segmask ^ 31;
    let min_lane = lane & segmask;
    let max_lane = min_lane | (cval & inv_seg);
    let (j, pval): (i32, bool) = match mode {
        "up" => {
            let j = (lane as i32) - (bval as i32);
            (j, j >= (max_lane as i32))
        }
        "down" => {
            let j = (lane + bval) as i32;
            (j, (j as u32) <= max_lane)
        }
        "bfly" => {
            let j = (lane ^ bval) as i32;
            (j, (j as u32) <= max_lane)
        }
        "idx" => {
            let j = (min_lane | (bval & inv_seg)) as i32;
            (j, (j as u32) <= max_lane)
        }
        _ => unreachable!(),
    };
    let src_lane = if pval { j as u32 } else { lane };
    (warp_vals[src_lane as usize], u32::from(pval))
}

fn cpu_dp4a(a: u32, b: u32, c: u32, a_signed: bool, b_signed: bool) -> u32 {
    let mut acc = c as i32;
    for k in 0..4u32 {
        let ab = ((a >> (k * 8)) & 0xFF) as u8;
        let bb = ((b >> (k * 8)) & 0xFF) as u8;
        let ea = if a_signed {
            (ab as i8) as i32
        } else {
            i32::from(ab)
        };
        let eb = if b_signed {
            (bb as i8) as i32
        } else {
            i32::from(bb)
        };
        acc = acc.wrapping_add(ea.wrapping_mul(eb));
    }
    acc as u32
}

fn cpu_bfe64(a: u64, pos_in: u32, len_in: u32, signed: bool, width: u32) -> u64 {
    let pos = pos_in & 0xFF;
    let len = len_in & 0xFF;
    let msb = width - 1;
    let mask = if width == 32 { 0xFFFF_FFFF } else { u64::MAX };
    let a = a & mask;
    let sbit = if !signed || len == 0 {
        0u64
    } else {
        let idx = (pos + len - 1).min(msb);
        (a >> idx) & 1
    };
    let mut out = 0u64;
    for i in 0..width {
        let bit = if i < len && pos + i <= msb {
            (a >> (pos + i)) & 1
        } else {
            sbit
        };
        out |= bit << i;
    }
    out
}

fn cpu_bfi64(a: u64, b: u64, pos_in: u32, len_in: u32, width: u32) -> u64 {
    let pos = pos_in & 0xFF;
    let len = len_in & 0xFF;
    let msb = width - 1;
    let mask = if width == 32 { 0xFFFF_FFFF } else { u64::MAX };
    let mut f = b & mask;
    for i in 0..len {
        if pos + i > msb {
            break;
        }
        let bit = (a >> i) & 1;
        f = (f & !(1u64 << (pos + i))) | (bit << (pos + i));
    }
    f
}

fn cpu_prmt32(a: u32, b: u32, c: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..4u32 {
        let sel = (c >> (i * 4)) & 0xF;
        let idx = sel & 7;
        let src = if idx < 4 { a } else { b };
        let byte = (src >> ((idx & 3) * 8)) & 0xFF;
        let chosen = if (sel & 8) != 0 {
            if (byte & 0x80) != 0 { 0xFF } else { 0x00 }
        } else {
            byte
        };
        out |= chosen << (i * 8);
    }
    out
}

#[test]
fn live_rx590_warp32_and_dp4a_strict_differential() {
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

        // CUDA ABI virtual warp width is 32 (emulated on physical Polaris GCN wave64).
        let mut cuda_warp_size = 0;
        assert_eq!(
            cuDeviceGetAttribute(&mut cuda_warp_size, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuda_warp_size, 32);
        assert_eq!(amdrive_core::IsaTarget::Gfx803.wavefront_size(), 64);

        let mut module: CUmodule = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut module, WARP32_DP4A_PTX.as_ptr().cast()),
            CUresult::CUDA_SUCCESS
        );

        let mut fn_lane: CUfunction = ptr::null_mut();
        let mut fn_shfl: CUfunction = ptr::null_mut();
        let mut fn_vote: CUfunction = ptr::null_mut();
        let mut fn_div: CUfunction = ptr::null_mut();
        let mut fn_reduce: CUfunction = ptr::null_mut();
        let mut fn_dp4a: CUfunction = ptr::null_mut();
        assert_eq!(
            cuModuleGetFunction(&mut fn_lane, module, c"lane_specials_kernel".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_shfl, module, c"shfl_all_modes_kernel".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_vote, module, c"vote_active_kernel".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_div, module, c"divergent_warp32_kernel".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_reduce, module, c"warp_reduce_f32_kernel".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_dp4a, module, c"dp4a_4variants_kernel".as_ptr()),
            CUresult::CUDA_SUCCESS
        );

        let block_sizes: &[u32] = &[17, 32, 33, 48, 64, 65, 96, 128];

        // 1. %laneid + all 5 %lanemask_* across all block sizes (incl. partial & multi-wave)
        for &bdim in block_sizes {
            let n = bdim * 2;
            let mut d_out: CUdeviceptr = 0;
            assert_eq!(
                cuMemAlloc_v2(&mut d_out, (n as usize) * 24),
                CUresult::CUDA_SUCCESS
            );
            let mut n_u32 = n;
            let mut params: [*mut c_void; 2] = [
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_lane,
                    2,
                    1,
                    1,
                    bdim,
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
            let mut got = vec![0u32; (n as usize) * 6];
            assert_eq!(
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, got.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            for tid in 0..n {
                // In RADV Wave64, SubgroupLocalInvocationId == (linear_tid % 64), so
                // lane32 == (linear_tid % 64) & 31 == (tid % bdim) & 31.
                let tid_in_cta = tid % bdim;
                let lane = tid_in_cta & 31;
                let eq = 1u32 << lane;
                let lt = eq.wrapping_sub(1);
                let le = eq | lt;
                let gt = !le;
                let ge = !lt;
                let base = (tid as usize) * 6;
                assert_eq!(
                    &got[base..base + 6],
                    &[lane, eq, lt, le, gt, ge],
                    "lane special mismatch bdim={bdim} tid={tid}"
                );
            }
            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
        }

        // 2. All 4 shfl.sync modes across clamp/segmask, masks, and block sizes
        let shfl_configs: &[(u32, u32, u32, u32)] = &[
            // (bdim, delta/idx, c, mask)
            (64, 1, 31, 0xFFFF_FFFF),
            (64, 5, 0, 0xFFFF_FFFF),
            (64, 3, (24 << 8) | 31, 0xFFFF_FFFF), // width=8, max=31
            (64, 3, 24 << 8, 0x00FF_00FF),        // width=8, min=0 for .up
            (64, 7, 20, 0x5555_5555),             // full warp clamp at lane 20
            (64, 2, (28 << 8) | 2, 0xFFFF_FFFF),  // width=4 clamp=2
            (32, 3, 31, 0xFFFF_FFFF),
            (33, 1, 31, 0xFFFF_FFFF),
            (48, 4, 0, 0xFFFF_FFFF),
            (96, 2, 31, 0xFFFF_FFFF),
            (128, 7, 15, 0xFFFF_FFFF),
        ];
        for &(bdim, delta, c_val, mask) in shfl_configs {
            let n = bdim * 2;
            // Unique per-thread values mixing warp_id and lane so ANY cross-warp leak is caught!
            let h_in: Vec<u32> = (0..n).map(|i| 0xA000_0000u32 | (i * 131 + 7)).collect();
            let mut d_in: CUdeviceptr = 0;
            let mut d_out: CUdeviceptr = 0;
            assert_eq!(
                cuMemAlloc_v2(&mut d_in, (n as usize) * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_out, (n as usize) * 32),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_in, h_in.as_ptr().cast(), (n as usize) * 4),
                CUresult::CUDA_SUCCESS
            );
            let mut d_arg = delta;
            let mut c_arg = c_val;
            let mut m_arg = mask;
            let mut n_arg = n;
            let mut params: [*mut c_void; 6] = [
                (&mut d_in as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut d_arg as *mut u32).cast(),
                (&mut c_arg as *mut u32).cast(),
                (&mut m_arg as *mut u32).cast(),
                (&mut n_arg as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_shfl,
                    2,
                    1,
                    1,
                    bdim,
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
            let mut got = vec![0u32; (n as usize) * 8];
            assert_eq!(
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, got.len() * 4),
                CUresult::CUDA_SUCCESS
            );

            for cta in 0..2u32 {
                let cta_base = cta * bdim;
                let num_subwarps = bdim.div_ceil(32);
                for sw in 0..num_subwarps {
                    let valid_lanes = (bdim - sw * 32).min(32);
                    let mut wvals = [0u32; 32];
                    for l in 0..valid_lanes {
                        wvals[l as usize] = h_in[(cta_base + sw * 32 + l) as usize];
                    }
                    for l in 0..valid_lanes {
                        let gid = (cta_base + sw * 32 + l) as usize;
                        let (idx_v, idx_p) = cpu_shfl_step(&wvals, l, delta, c_val, "idx");
                        let (up_v, up_p) = cpu_shfl_step(&wvals, l, delta, c_val, "up");
                        let (dn_v, dn_p) = cpu_shfl_step(&wvals, l, delta, c_val, "down");
                        let (bf_v, bf_p) = cpu_shfl_step(&wvals, l, delta, c_val, "bfly");
                        // Only assert value when target lane is within active sub-warp (`valid_lanes`),
                        // since reading beyond valid CTA lanes is undefined on NVIDIA too when c=31.
                        let target_in_valid = |mode: &str, p: u32| -> bool {
                            if p == 0 {
                                return true;
                            }
                            let bval = delta & 31;
                            let segmask = (c_val >> 8) & 31;
                            let j = match mode {
                                "up" => l - bval,
                                "down" => l + bval,
                                "bfly" => l ^ bval,
                                _ => (l & segmask) | (bval & (segmask ^ 31)),
                            };
                            j < valid_lanes
                        };
                        let base = gid * 8;
                        assert_eq!(got[base + 1], idx_p, "idx_p bdim={bdim} gid={gid}");
                        if target_in_valid("idx", idx_p) {
                            assert_eq!(got[base], idx_v, "idx_v bdim={bdim} gid={gid}");
                        }
                        assert_eq!(got[base + 3], up_p, "up_p bdim={bdim} gid={gid}");
                        if target_in_valid("up", up_p) {
                            assert_eq!(got[base + 2], up_v, "up_v bdim={bdim} gid={gid}");
                        }
                        assert_eq!(got[base + 5], dn_p, "dn_p bdim={bdim} gid={gid}");
                        if target_in_valid("down", dn_p) {
                            assert_eq!(got[base + 4], dn_v, "dn_v bdim={bdim} gid={gid}");
                        }
                        assert_eq!(got[base + 7], bf_p, "bf_p bdim={bdim} gid={gid}");
                        if target_in_valid("bfly", bf_p) {
                            assert_eq!(got[base + 6], bf_v, "bf_v bdim={bdim} gid={gid}");
                        }
                    }
                }
            }

            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        }

        // 3. vote.sync.{ballot,any,all,uni} + activemask across partial warps and partial masks
        for &bdim in block_sizes {
            for &mask in &[0xFFFF_FFFFu32, 0x00FF_00FFu32, 0x5555_5555u32] {
                let n = bdim;
                // Pattern exercises warp0 all-false vs warp1 mixed, and uniform cases
                let h_pred: Vec<u32> = (0..n)
                    .map(|tid| {
                        let sw = tid >> 5;
                        let lane = tid & 31;
                        if sw == 0 {
                            u32::from(lane % 3 == 0)
                        } else if sw == 1 {
                            1 // all true in warp 1!
                        } else {
                            0 // all false in warp 2+!
                        }
                    })
                    .collect();
                let mut d_in: CUdeviceptr = 0;
                let mut d_out: CUdeviceptr = 0;
                assert_eq!(
                    cuMemAlloc_v2(&mut d_in, (n as usize) * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut d_out, (n as usize) * 28),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(d_in, h_pred.as_ptr().cast(), (n as usize) * 4),
                    CUresult::CUDA_SUCCESS
                );
                let mut m_arg = mask;
                let mut n_arg = n;
                let mut params: [*mut c_void; 4] = [
                    (&mut d_in as *mut CUdeviceptr).cast(),
                    (&mut d_out as *mut CUdeviceptr).cast(),
                    (&mut m_arg as *mut u32).cast(),
                    (&mut n_arg as *mut u32).cast(),
                ];
                assert_eq!(
                    cuLaunchKernel(
                        fn_vote,
                        1,
                        1,
                        1,
                        bdim,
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
                let mut got = vec![0u32; (n as usize) * 7];
                assert_eq!(
                    cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, got.len() * 4),
                    CUresult::CUDA_SUCCESS
                );

                let num_sw = bdim.div_ceil(32);
                for sw in 0..num_sw {
                    let valid_lanes = (bdim - sw * 32).min(32);
                    let exp_active = if valid_lanes == 32 {
                        0xFFFF_FFFFu32
                    } else {
                        (1u32 << valid_lanes) - 1
                    };
                    let mut pbits = 0u32;
                    for l in 0..valid_lanes {
                        if h_pred[(sw * 32 + l) as usize] != 0 {
                            pbits |= 1u32 << l;
                        }
                    }
                    let exp_part = exp_active & mask;
                    let exp_ballot = pbits & mask;
                    let exp_neg_ballot = (!pbits & exp_active) & mask;
                    let exp_any = u32::from(exp_ballot != 0);
                    let exp_all = u32::from(exp_ballot == exp_part);
                    let exp_uni = u32::from(exp_ballot == 0 || exp_ballot == exp_part);
                    let exp_neg_any = u32::from(exp_neg_ballot != 0);

                    for l in 0..valid_lanes {
                        let gid = (sw * 32 + l) as usize;
                        let base = gid * 7;
                        assert_eq!(
                            &got[base..base + 7],
                            &[
                                exp_active,
                                exp_ballot,
                                exp_neg_ballot,
                                exp_any,
                                exp_all,
                                exp_uni,
                                exp_neg_any
                            ],
                            "vote mismatch bdim={bdim} mask={mask:#x} sw={sw} l={l}"
                        );
                    }
                }

                assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
            }
        }

        // 4. Divergent control flow (`if (lane < 16)` + `if (tid & 1)`) with bdim = 96
        {
            let n = 96u32;
            let h_in: Vec<u32> = (0..n).map(|i| 1000 + i).collect();
            let mut d_in: CUdeviceptr = 0;
            let mut d_out: CUdeviceptr = 0;
            assert_eq!(
                cuMemAlloc_v2(&mut d_in, (n as usize) * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_out, (n as usize) * 16),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_in, h_in.as_ptr().cast(), (n as usize) * 4),
                CUresult::CUDA_SUCCESS
            );
            let mut n_arg = n;
            let mut params: [*mut c_void; 3] = [
                (&mut d_in as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut n_arg as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_div,
                    1,
                    1,
                    1,
                    n,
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
            let mut got = vec![0u32; (n as usize) * 4];
            assert_eq!(
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, got.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            for tid in 0..n {
                let lane = tid & 31;
                let base = (tid as usize) * 4;
                let (exp_ahalf, exp_shfl) = if lane < 16 {
                    (0x0000_FFFFu32, h_in[(tid ^ 1) as usize])
                } else {
                    (0, 0)
                };
                let (exp_aodd, exp_bodd) = if (tid & 1) != 0 {
                    (0xAAAA_AAAAu32, 0xAAAA_A800u32) // odd lanes > 10: bits 11,13,...,31
                } else {
                    (0, 0)
                };
                assert_eq!(
                    &got[base..base + 4],
                    &[exp_ahalf, exp_shfl, exp_aodd, exp_bodd],
                    "divergent warp32 mismatch tid={tid}"
                );
            }
            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        }

        // 5. Float warp butterfly reduction inside .func across 64 threads (2 warps)
        {
            let n = 64u32;
            let h_in: Vec<f32> = (0..n)
                .map(|i| {
                    if i < 32 {
                        (i as f32) + 1.0
                    } else {
                        ((i - 32) as f32) * 0.5
                    }
                })
                .collect();
            let mut d_in: CUdeviceptr = 0;
            let mut d_out: CUdeviceptr = 0;
            assert_eq!(
                cuMemAlloc_v2(&mut d_in, (n as usize) * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_out, (n as usize) * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_in, h_in.as_ptr().cast(), (n as usize) * 4),
                CUresult::CUDA_SUCCESS
            );
            let mut n_arg = n;
            let mut params: [*mut c_void; 3] = [
                (&mut d_in as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut n_arg as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_reduce,
                    1,
                    1,
                    1,
                    n,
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
            let mut got = vec![0.0f32; n as usize];
            assert_eq!(
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, got.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            let sum_w0: f32 = (1..=32).map(|x| x as f32).sum(); // 528.0
            let sum_w1: f32 = (0..32).map(|x| (x as f32) * 0.5).sum(); // 248.0
            for (tid, &val) in got.iter().enumerate() {
                let exp = if tid < 32 { sum_w0 } else { sum_w1 };
                assert_eq!(
                    val.to_bits(),
                    exp.to_bits(),
                    "warp_reduce_f32 mismatch at tid={tid}: got={val} exp={exp}",
                );
            }
            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        }

        // 6. All 4 DP4A variants with edge-case bytes & overflow wrapping (STRICT 0-diff!)
        {
            let edge_cases: &[(u32, u32, u32)] = &[
                (0x0000_0000, 0x0000_0000, 0),
                (0x7F7F_7F7F, 0x7F7F_7F7F, 12345),
                (0x8080_8080, 0x8080_8080, 0),
                (0x8080_8080, 0x0101_0101, 0),
                (0xFFFF_FFFF, 0xFFFF_FFFF, 0),
                (0xFFFF_FFFF, 0x0102_0304, -100i32 as u32),
                (0x807F_FF00, 0x7F80_00FF, i32::MAX as u32),
                (0x807F_FF01, 0x807F_FF01, i32::MIN as u32),
                (0x1234_5678, 0x9ABC_DEF0, u32::MAX),
                (0xF0E1_D2C3, 0x0F1E_2D3C, 0x7FFF_FFFE),
            ];
            let total = 1024usize;
            let mut h_a = Vec::with_capacity(total);
            let mut h_b = Vec::with_capacity(total);
            let mut h_c = Vec::with_capacity(total);
            for &(a, b, c) in edge_cases {
                h_a.push(a);
                h_b.push(b);
                h_c.push(c);
            }
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            while h_a.len() < total {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                h_a.push(rng as u32);
                rng = rng.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
                h_b.push((rng >> 16) as u32);
                rng = rng.wrapping_mul(0x2545_F491_4F6C_DD1D).wrapping_add(1);
                h_c.push((rng >> 32) as u32);
            }

            let mut d_a: CUdeviceptr = 0;
            let mut d_b: CUdeviceptr = 0;
            let mut d_c: CUdeviceptr = 0;
            let mut d_out: CUdeviceptr = 0;
            assert_eq!(cuMemAlloc_v2(&mut d_a, total * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_b, total * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_c, total * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemAlloc_v2(&mut d_out, total * 16),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_a, h_a.as_ptr().cast(), total * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_b, h_b.as_ptr().cast(), total * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_c, h_c.as_ptr().cast(), total * 4),
                CUresult::CUDA_SUCCESS
            );

            let mut n_arg = total as u32;
            let mut params: [*mut c_void; 5] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_c as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut n_arg as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_dp4a,
                    (total as u32) / 64,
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
            let mut got = vec![0u32; total * 4];
            assert_eq!(
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, got.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            for i in 0..total {
                let exp_ss = cpu_dp4a(h_a[i], h_b[i], h_c[i], true, true);
                let exp_uu = cpu_dp4a(h_a[i], h_b[i], h_c[i], false, false);
                let exp_su = cpu_dp4a(h_a[i], h_b[i], h_c[i], true, false);
                let exp_us = cpu_dp4a(h_a[i], h_b[i], h_c[i], false, true);
                assert_eq!(
                    &got[i * 4..i * 4 + 4],
                    &[exp_ss, exp_uu, exp_su, exp_us],
                    "dp4a mismatch at {i}: a={:#x} b={:#x} c={:#x}",
                    h_a[i],
                    h_b[i],
                    h_c[i]
                );
            }

            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_c), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
        }

        // 7. 2D blockDim [16,4,1] + predicated @%p shfl/vote + exit
        {
            let mut fn_2d: CUfunction = ptr::null_mut();
            assert_eq!(
                cuModuleGetFunction(&mut fn_2d, module, c"lane_2d_kernel".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            let n = 64u32;
            let mut d_out: CUdeviceptr = 0;
            assert_eq!(
                cuMemAlloc_v2(&mut d_out, (n as usize) * 16),
                CUresult::CUDA_SUCCESS
            );
            let mut n_arg = n;
            let mut params: [*mut c_void; 2] = [
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut n_arg as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_2d,
                    1,
                    1,
                    1,
                    16,
                    4,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut()
                ),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let mut got = vec![0u32; (n as usize) * 4];
            assert_eq!(
                cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, got.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            for tid in 0..n {
                let lane = tid & 31;
                let warp_base = tid & !31;
                let exp_idx0 = if lane < 16 { warp_base } else { 999 };
                let exp_ballot = if lane < 16 { 0x0000_FFFF } else { 0 };
                let b = (tid as usize) * 4;
                assert_eq!(
                    &got[b..b + 4],
                    &[lane, tid ^ 1, exp_idx0, exp_ballot],
                    "2D/predicated warp32 mismatch tid={tid}"
                );
            }
            assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
        }

        // 8. Bit-ops: popc, clz, brev, bfe, bfi, prmt (STRICT 0-diff vs PTX ISA oracle!)
        {
            let mut fn_bit: CUfunction = ptr::null_mut();
            assert_eq!(
                cuModuleGetFunction(&mut fn_bit, module, c"bitops_verify_kernel".as_ptr()),
                CUresult::CUDA_SUCCESS
            );
            let cases: &[(u64, u64, u32, u32, u32)] = &[
                (0, 0xFFFF_FFFF_FFFF_FFFF, 0, 0, 0x3210),
                (0, 0x1234_5678_9ABC_DEF0, 0, 32, 0x7654),
                (0x0000_0000_8000_0001, 0xAAAA_5555_1111_2222, 4, 8, 0x9810),
                (0x8000_0000_0000_0000, 0x0102_0304_0506_0708, 63, 1, 0xBA98),
                (0xF0E1_D2C3_B4A5_9687, 0x1357_9BDF_2468_ACE0, 12, 20, 0x369C),
                (0x7FFF_FFFF_8000_0000, 0x00FF_00FF_FF00_FF00, 31, 5, 0xFEDC),
                (0x1234_5678_9ABC_DEF0, 0x0FED_CBA9_8765_4321, 70, 5, 0x0123),
                (0x89AB_CDEF_0123_4567, 0x0000_0000_0000_0000, 5, 200, 0x4567),
            ];
            let total = 64usize;
            let mut h_a64 = Vec::with_capacity(total);
            let mut h_b64 = Vec::with_capacity(total);
            let mut h_pos = Vec::with_capacity(total);
            let mut h_len = Vec::with_capacity(total);
            let mut h_sel = Vec::with_capacity(total);
            for &(a, b, p, l, s) in cases {
                h_a64.push(a);
                h_b64.push(b);
                h_pos.push(p);
                h_len.push(l);
                h_sel.push(s);
            }
            let mut rng = 0x1234_5678_9ABC_DEF1u64;
            while h_a64.len() < total {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                h_a64.push(rng);
                rng = rng.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
                h_b64.push(rng);
                h_pos.push(((rng >> 8) as u32) % 72);
                h_len.push(((rng >> 16) as u32) % 72);
                h_sel.push((rng >> 32) as u32);
            }
            let mut d_a64: CUdeviceptr = 0;
            let mut d_b64: CUdeviceptr = 0;
            let mut d_pos: CUdeviceptr = 0;
            let mut d_len: CUdeviceptr = 0;
            let mut d_sel: CUdeviceptr = 0;
            let mut d_out32: CUdeviceptr = 0;
            let mut d_out64: CUdeviceptr = 0;
            assert_eq!(cuMemAlloc_v2(&mut d_a64, total * 8), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_b64, total * 8), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_pos, total * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_len, total * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_sel, total * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemAlloc_v2(&mut d_out32, total * 36),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_out64, total * 32),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_a64, h_a64.as_ptr().cast(), total * 8),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_b64, h_b64.as_ptr().cast(), total * 8),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_pos, h_pos.as_ptr().cast(), total * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_len, h_len.as_ptr().cast(), total * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_sel, h_sel.as_ptr().cast(), total * 4),
                CUresult::CUDA_SUCCESS
            );
            let mut n_arg = total as u32;
            let mut params: [*mut c_void; 8] = [
                (&mut d_a64 as *mut CUdeviceptr).cast(),
                (&mut d_b64 as *mut CUdeviceptr).cast(),
                (&mut d_pos as *mut CUdeviceptr).cast(),
                (&mut d_len as *mut CUdeviceptr).cast(),
                (&mut d_sel as *mut CUdeviceptr).cast(),
                (&mut d_out32 as *mut CUdeviceptr).cast(),
                (&mut d_out64 as *mut CUdeviceptr).cast(),
                (&mut n_arg as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    fn_bit,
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
            let mut got32 = vec![0u32; total * 9];
            let mut got64 = vec![0u64; total * 4];
            assert_eq!(
                cuMemcpyDtoH_v2(got32.as_mut_ptr().cast(), d_out32, got32.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyDtoH_v2(got64.as_mut_ptr().cast(), d_out64, got64.len() * 8),
                CUresult::CUDA_SUCCESS
            );
            for i in 0..total {
                let a64 = h_a64[i];
                let b64 = h_b64[i];
                let a32 = a64 as u32;
                let b32 = b64 as u32;
                let p = h_pos[i];
                let l = h_len[i];
                let s = h_sel[i];
                let exp32 = [
                    a32.count_ones(),
                    a64.count_ones(),
                    a32.leading_zeros(),
                    a64.leading_zeros(),
                    a32.reverse_bits(),
                    cpu_bfe64(u64::from(a32), p, l, false, 32) as u32,
                    cpu_bfe64(u64::from(a32), p, l, true, 32) as u32,
                    cpu_bfi64(u64::from(a32), u64::from(b32), p, l, 32) as u32,
                    cpu_prmt32(a32, b32, s),
                ];
                let exp64 = [
                    a64.reverse_bits(),
                    cpu_bfe64(a64, p, l, false, 64),
                    cpu_bfe64(a64, p, l, true, 64),
                    cpu_bfi64(a64, b64, p, l, 64),
                ];
                assert_eq!(
                    &got32[i * 9..i * 9 + 9],
                    &exp32,
                    "bitops32 mismatch at {i}: a32={a32:#x} b32={b32:#x} p={p} l={l} s={s:#x}"
                );
                assert_eq!(
                    &got64[i * 4..i * 4 + 4],
                    &exp64,
                    "bitops64 mismatch at {i}: a64={a64:#x} b64={b64:#x} p={p} l={l}"
                );
            }
            for ptr in [d_out64, d_out32, d_sel, d_len, d_pos, d_b64, d_a64] {
                assert_eq!(cuMemFree_v2(ptr), CUresult::CUDA_SUCCESS);
            }
        }

        assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
    }
}
