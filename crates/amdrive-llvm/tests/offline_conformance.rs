//! End-to-end offline conformance verification for the native Polaris 10 (`gfx803`)
//! compilation, code object loading, memory mapping, kernarg layout, and PM4 IB
//! validation pipeline — strictly offline with ZERO hardware ring submission (Rule #8 & #24).

use amdrive_codeobject::{KernargLayout, UserSgprInputs, build_kernarg_buffer};
use amdrive_core::{ContextId, GpuVa, MemoryDomain};
use amdrive_llvm::compile_ptx_to_gfx803;
use amdrive_memory::{DEFAULT_GPU_PAGE_SIZE, GpuMemoryManager};
use amdrive_polaris::pm4::{ComputeDispatchDesc, HsaDispatchPacket, Pm4Builder};
use amdrive_polaris::pm4_validator::validate_polaris_compute_ib;
use std::path::Path;

fn fixture_path(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/cuda-api")
        .join(name)
}

#[test]
fn all_ptx_fixtures_compile_to_valid_gfx803_elf_and_conformant_polaris_pm4_ib() {
    let fixtures = [
        (
            "vector_add_i32.ptx",
            "vector_add_i32",
            [1024, 1, 1],
            [64, 1, 1],
        ),
        (
            "vector_sub_i32.ptx",
            "vector_sub_i32",
            [1024, 1, 1],
            [64, 1, 1],
        ),
        (
            "vector_mul_i32.ptx",
            "vector_mul_i32",
            [1024, 1, 1],
            [64, 1, 1],
        ),
        (
            "vector_add_f32.ptx",
            "vector_add_f32",
            [1024, 1, 1],
            [64, 1, 1],
        ),
        ("matmul_i32.ptx", "matmul_i32", [8, 8, 1], [8, 8, 1]),
    ];

    let mut mem = GpuMemoryManager::new(
        GpuVa::new(0x0001_0000_0000),
        1024 * 1024 * 1024,
        512 * 1024 * 1024,
        DEFAULT_GPU_PAGE_SIZE,
    )
    .expect("mem manager");
    let ctx_id = ContextId::new(1).expect("ctx id");

    for (file, kernel_name, grid_dim, block_dim) in fixtures {
        let src = std::fs::read_to_string(fixture_path(file))
            .unwrap_or_else(|e| panic!("failed reading {file}: {e}"));
        let compiled = compile_ptx_to_gfx803(&src)
            .unwrap_or_else(|e| panic!("failed compiling {file} to gfx803: {e}"));

        assert!(
            compiled.kernel_names.iter().any(|k| k == kernel_name),
            "missing kernel `{kernel_name}` in {file}"
        );

        let loaded = compiled
            .code_object
            .kernels
            .get(kernel_name)
            .unwrap_or_else(|| panic!("missing parsed ELF kernel descriptor for {kernel_name}"));
        let params = compiled
            .kernel_params
            .get(kernel_name)
            .expect("kernel params");

        // Verify zero scratch spilling after LLVM 21 -O2 pass pipeline.
        assert_eq!(
            loaded.descriptor.private_segment_fixed_size, 0,
            "{kernel_name} must require 0 scratch bytes"
        );
        assert_eq!(
            loaded.descriptor.compute_pgm_rsrc2 & 1,
            0,
            "{kernel_name} SCRATCH_EN must be 0"
        );
        assert!(loaded.code_size > 0);
        assert!(loaded.text_offset + loaded.code_size <= compiled.code_object.text_bytes.len());

        // Allocate aligned code, dispatch packet, and kernarg GPU VAs inside context VA space.
        let code_alloc = mem
            .allocate(
                ctx_id,
                loaded.code_size.max(4096) as u64,
                4096,
                MemoryDomain::Vram,
            )
            .expect("alloc code VA");
        let dispatch_alloc = mem
            .allocate(ctx_id, 4096, 4096, MemoryDomain::Gtt)
            .expect("alloc dispatch VA");
        let kernarg_alloc = mem
            .allocate(ctx_id, 4096, 4096, MemoryDomain::Gtt)
            .expect("alloc kernarg VA");

        // Build COv5/v6 kernarg buffer with 3 device pointers + u32 N + implicit args.
        let layout = KernargLayout::from_params(params, loaded.descriptor.kernarg_size as usize);
        let arg_a = 0x0001_1000_0000u64.to_le_bytes();
        let arg_b = 0x0001_1010_0000u64.to_le_bytes();
        let arg_c = 0x0001_1020_0000u64.to_le_bytes();
        let arg_n = 65_536u32.to_le_bytes();
        let kernarg_bytes = build_kernarg_buffer(
            &layout,
            &[&arg_a, &arg_b, &arg_c, &arg_n],
            grid_dim,
            block_dim,
        )
        .expect("kernarg buffer");
        assert!(kernarg_bytes.len() >= loaded.descriptor.kernarg_size as usize);

        // Verify HSA AQL dispatch packet serialization matches expected offsets.
        let pkt = HsaDispatchPacket {
            header: 0x0002,
            setup: 3,
            workgroup_size_x: block_dim[0] as u16,
            workgroup_size_y: block_dim[1] as u16,
            workgroup_size_z: block_dim[2] as u16,
            reserved0: 0,
            grid_size_x: grid_dim[0] * block_dim[0],
            grid_size_y: grid_dim[1] * block_dim[1],
            grid_size_z: grid_dim[2] * block_dim[2],
            private_segment_size: loaded.descriptor.private_segment_fixed_size,
            group_segment_size: loaded.descriptor.group_segment_fixed_size,
            kernel_object: code_alloc.va.raw(),
            kernarg_address: kernarg_alloc.va.raw(),
            reserved2: 0,
            completion_signal: 0,
        };
        let pkt_bytes = pkt.to_le_bytes();
        assert_eq!(
            u16::from_le_bytes([pkt_bytes[4], pkt_bytes[5]]),
            block_dim[0] as u16
        );
        assert_eq!(
            u16::from_le_bytes([pkt_bytes[6], pkt_bytes[7]]),
            block_dim[1] as u16
        );

        let user_sgprs = loaded.descriptor.pack_user_sgprs(UserSgprInputs {
            dispatch_ptr: dispatch_alloc.va,
            queue_ptr: GpuVa::NULL,
            kernarg_ptr: kernarg_alloc.va,
            dispatch_id: 1,
        });
        assert_eq!(
            user_sgprs.len() as u32,
            loaded.descriptor.declared_user_sgpr_count()
        );

        let mut ib_storage = [0u32; 128];
        let mut pm4 = Pm4Builder::new(&mut ib_storage);
        pm4.emit_compute_dispatch_ib(&ComputeDispatchDesc {
            code_va: code_alloc.va,
            pgm_rsrc1: loaded.descriptor.compute_pgm_rsrc1,
            pgm_rsrc2: loaded.descriptor.compute_pgm_rsrc2,
            total_lds_bytes: loaded.descriptor.group_segment_fixed_size,
            user_sgprs: &user_sgprs,
            grid_dim,
            block_dim,
        })
        .expect("emit compute IB");

        let decoded = validate_polaris_compute_ib(pm4.as_dwords())
            .unwrap_or_else(|e| panic!("PM4 IB conformance failed for {kernel_name}: {e:?}"));

        assert_eq!(decoded.code_va, code_alloc.va.raw());
        assert_eq!(decoded.grid_dim, grid_dim);
        assert_eq!(decoded.block_dim, block_dim);
        assert_eq!(
            decoded.declared_user_sgprs,
            loaded.descriptor.declared_user_sgpr_count()
        );
        assert_eq!(decoded.written_user_sgprs, decoded.declared_user_sgprs);
        assert!(decoded.has_pre_cache_sync);
        assert!(decoded.has_cs_partial_flush);
        assert!(decoded.has_post_cache_sync);

        mem.free(ctx_id, code_alloc.handle).expect("free code");
        mem.free(ctx_id, dispatch_alloc.handle)
            .expect("free dispatch");
        mem.free(ctx_id, kernarg_alloc.handle)
            .expect("free kernarg");
    }

    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(mem.live_allocation_count(), 0);
}

#[test]
fn shared_memory_lds_ptx_kernels_compile_to_gfx803_ds_ops_and_valid_pm4_ib() {
    let lds_fixtures = [
        ("shared_reverse_i32.ptx", "shared_reverse_i32"),
        ("reduce_sum_i32.ptx", "reduce_sum_i32"),
    ];
    for (file, kernel_name) in lds_fixtures {
        let src = std::fs::read_to_string(fixture_path(file))
            .unwrap_or_else(|e| panic!("failed reading {file}: {e}"));
        let compiled = compile_ptx_to_gfx803(&src)
            .unwrap_or_else(|e| panic!("failed compiling {file} to gfx803: {e}"));

        assert!(
            compiled.gcn_asm.contains("ds_write_b32"),
            "{kernel_name} must emit real GCN ds_write_b32:\n{}",
            compiled.gcn_asm
        );
        assert!(
            compiled.gcn_asm.contains("ds_read_b32"),
            "{kernel_name} must emit real GCN ds_read_b32:\n{}",
            compiled.gcn_asm
        );
        assert!(
            compiled.gcn_asm.contains("s_barrier"),
            "{kernel_name} must emit real GCN s_barrier:\n{}",
            compiled.gcn_asm
        );

        let loaded = compiled
            .code_object
            .kernels
            .get(kernel_name)
            .expect("parsed LDS kernel");
        assert_eq!(
            loaded.descriptor.group_segment_fixed_size, 256,
            "{kernel_name} must declare 256B static LDS (64 x u32)"
        );
        assert_eq!(
            loaded.descriptor.private_segment_fixed_size, 0,
            "{kernel_name} must require 0 scratch bytes"
        );
        assert_eq!(loaded.descriptor.compute_pgm_rsrc2 & 1, 0);

        let user_sgprs = loaded.descriptor.pack_user_sgprs(UserSgprInputs {
            dispatch_ptr: GpuVa::new(0x0001_0001_0000),
            queue_ptr: GpuVa::NULL,
            kernarg_ptr: GpuVa::new(0x0001_0002_0000),
            dispatch_id: 2,
        });
        let mut ib_storage = [0u32; 128];
        let mut pm4 = Pm4Builder::new(&mut ib_storage);
        pm4.emit_compute_dispatch_ib(&ComputeDispatchDesc {
            code_va: GpuVa::new(0x0001_0000_0100),
            pgm_rsrc1: loaded.descriptor.compute_pgm_rsrc1,
            pgm_rsrc2: loaded.descriptor.compute_pgm_rsrc2,
            total_lds_bytes: loaded.descriptor.group_segment_fixed_size,
            user_sgprs: &user_sgprs,
            grid_dim: [1024, 1, 1],
            block_dim: [64, 1, 1],
        })
        .expect("emit LDS compute IB");

        let decoded = validate_polaris_compute_ib(pm4.as_dwords()).expect("validate LDS PM4 IB");
        assert_eq!(decoded.lds_bytes, 512); // ceil(256 / 512) * 512 = 1 Polaris LDS granule
        assert_eq!(decoded.written_user_sgprs, decoded.declared_user_sgprs);
    }
}

#[test]
fn extended_isa_gemm_atomic_rmsnorm_compile_to_zero_scratch_gfx803_elf_and_pm4() {
    let cases = [
        ("gemm_f32.ptx", "gemm_f32", "v_fma_f32", 0u32),
        (
            "atomic_sum_i32.ptx",
            "atomic_sum_i32",
            "flat_atomic_add",
            0u32,
        ),
        ("rmsnorm_f32.ptx", "rmsnorm_f32", "ds_write_b32", 256u32),
    ];
    for (file, name, expected_isa_substr, expected_lds) in cases {
        let src = std::fs::read_to_string(fixture_path(file))
            .unwrap_or_else(|e| panic!("failed reading {file}: {e}"));
        let compiled =
            compile_ptx_to_gfx803(&src).unwrap_or_else(|e| panic!("failed compiling {file}: {e}"));
        assert!(
            compiled.gcn_asm.contains(expected_isa_substr),
            "{name} missing expected GCN ISA `{expected_isa_substr}`:\n{}",
            compiled.gcn_asm
        );
        let loaded = compiled.code_object.kernels.get(name).expect("kernel");
        assert_eq!(loaded.descriptor.private_segment_fixed_size, 0);
        assert_eq!(loaded.descriptor.group_segment_fixed_size, expected_lds);
        assert_eq!(loaded.descriptor.compute_pgm_rsrc2 & 1, 0);

        let user_sgprs = loaded.descriptor.pack_user_sgprs(UserSgprInputs {
            dispatch_ptr: GpuVa::new(0x0001_0001_0000),
            queue_ptr: GpuVa::NULL,
            kernarg_ptr: GpuVa::new(0x0001_0002_0000),
            dispatch_id: 3,
        });
        let mut ib = [0u32; 128];
        let mut pm4 = Pm4Builder::new(&mut ib);
        pm4.emit_compute_dispatch_ib(&ComputeDispatchDesc {
            code_va: GpuVa::new(0x0001_0000_0100),
            pgm_rsrc1: loaded.descriptor.compute_pgm_rsrc1,
            pgm_rsrc2: loaded.descriptor.compute_pgm_rsrc2,
            total_lds_bytes: loaded.descriptor.group_segment_fixed_size,
            user_sgprs: &user_sgprs,
            grid_dim: [8, 8, 1],
            block_dim: [8, 8, 1],
        })
        .expect("emit IB");
        validate_polaris_compute_ib(pm4.as_dwords()).expect("validate PM4 IB");
    }
}

#[test]
fn warp32_and_dp4a_ptx_compile_to_zero_scratch_gfx803_elf_and_pm4() {
    let warp32_ptx = r#"
.version 7.0
.target sm_61
.address_size 64

.visible .entry warp32_all_ops(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .pred %p<6>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<6>;

    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra L_END;

    mad.wide.u32 %rd3, %r2, 4, %rd1;
    mad.wide.u32 %rd4, %r2, 4, %rd2;
    ld.global.u32 %r3, [%rd3];

    mov.u32 %r4, %laneid;
    mov.u32 %r5, %lanemask_eq;
    mov.u32 %r6, %lanemask_lt;
    mov.u32 %r7, %lanemask_le;
    mov.u32 %r8, %lanemask_gt;
    mov.u32 %r9, %lanemask_ge;
    activemask.b32 %r10;

    shfl.sync.down.b32 %r11|%p1, %r3, 1, 31, 0xffffffff;
    shfl.sync.up.b32 %r12|%p2, %r11, 1, 0, 0xffffffff;
    shfl.sync.bfly.b32 %r13, %r12, 16, 31, 0xffffffff;
    shfl.sync.idx.b32 %r14, %r13, 0, 31, 0xffffffff;

    vote.sync.ballot.b32 %r15, %p1, 0xffffffff;
    vote.ballot.sync.b32 %r16, !%p2, 0xffffffff;
    vote.sync.any.pred %p3, %p1, 0xffffffff;
    vote.all.sync %p4, %p2, 0xffffffff;
    vote.sync.uni.pred %p5, %p3, 0xffffffff;

    bar.warp.sync 0xffffffff;

    add.u32 %r17, %r4, %r5;
    add.u32 %r17, %r17, %r6;
    add.u32 %r17, %r17, %r7;
    add.u32 %r17, %r17, %r8;
    add.u32 %r17, %r17, %r9;
    add.u32 %r17, %r17, %r10;
    add.u32 %r17, %r17, %r14;
    add.u32 %r17, %r17, %r15;
    add.u32 %r17, %r17, %r16;
    selp.u32 %r18, 1, 0, %p4;
    selp.u32 %r19, 2, 0, %p5;
    add.u32 %r17, %r17, %r18;
    add.u32 %r17, %r17, %r19;
    st.global.u32 [%rd4], %r17;

L_END:
    ret;
}
"#;

    let dp4a_ptx = r#"
.version 7.0
.target sm_61
.address_size 64

.visible .entry dp4a_all_variants(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<9>;

    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra L_END;

    mad.wide.u32 %rd5, %r2, 4, %rd1;
    mad.wide.u32 %rd6, %r2, 4, %rd2;
    mad.wide.u32 %rd7, %r2, 4, %rd3;
    mad.wide.u32 %rd8, %r2, 4, %rd4;
    ld.global.u32 %r3, [%rd5];
    ld.global.u32 %r4, [%rd6];
    ld.global.u32 %r5, [%rd7];

    dp4a.s32.s32 %r6, %r3, %r4, %r5;
    dp4a.u32.u32 %r7, %r3, %r4, %r6;
    dp4a.s32.u32 %r8, %r3, %r4, %r7;
    dp4a.u32.s32 %r9, %r3, %r4, %r8;
    st.global.u32 [%rd8], %r9;

L_END:
    ret;
}
"#;

    let compiled_warp =
        compile_ptx_to_gfx803(warp32_ptx).expect("warp32_all_ops must compile to gfx803 ELF64");
    assert!(
        compiled_warp.gcn_asm.contains("v_mbcnt_lo_u32_b32"),
        "missing v_mbcnt_lo_u32_b32:\n{}",
        compiled_warp.gcn_asm
    );
    assert!(
        compiled_warp.gcn_asm.contains("v_mbcnt_hi_u32_b32"),
        "missing v_mbcnt_hi_u32_b32:\n{}",
        compiled_warp.gcn_asm
    );
    assert!(
        compiled_warp.gcn_asm.contains("ds_bpermute_b32"),
        "missing ds_bpermute_b32:\n{}",
        compiled_warp.gcn_asm
    );
    assert!(
        !compiled_warp.gcn_asm.contains("s_barrier"),
        "bar.warp.sync must NOT emit workgroup s_barrier:\n{}",
        compiled_warp.gcn_asm
    );
    let loaded_warp = compiled_warp
        .code_object
        .kernels
        .get("warp32_all_ops")
        .expect("warp32_all_ops descriptor");
    assert_eq!(loaded_warp.descriptor.private_segment_fixed_size, 0);
    assert_eq!(loaded_warp.descriptor.compute_pgm_rsrc2 & 1, 0);

    let compiled_dp4a =
        compile_ptx_to_gfx803(dp4a_ptx).expect("dp4a_all_variants must compile to gfx803 ELF64");
    assert!(
        !compiled_dp4a.gcn_asm.contains("v_dot4"),
        "Polaris gfx803 must NEVER emit gfx906 v_dot4:\n{}",
        compiled_dp4a.gcn_asm
    );
    let loaded_dp4a = compiled_dp4a
        .code_object
        .kernels
        .get("dp4a_all_variants")
        .expect("dp4a_all_variants descriptor");
    assert_eq!(loaded_dp4a.descriptor.private_segment_fixed_size, 0);
    assert_eq!(loaded_dp4a.descriptor.compute_pgm_rsrc2 & 1, 0);

    for (name, loaded) in [
        ("warp32_all_ops", loaded_warp),
        ("dp4a_all_variants", loaded_dp4a),
    ] {
        let user_sgprs = loaded.descriptor.pack_user_sgprs(UserSgprInputs {
            dispatch_ptr: GpuVa::new(0x0001_0001_0000),
            queue_ptr: GpuVa::NULL,
            kernarg_ptr: GpuVa::new(0x0001_0002_0000),
            dispatch_id: 4,
        });
        let mut ib = [0u32; 128];
        let mut pm4 = Pm4Builder::new(&mut ib);
        pm4.emit_compute_dispatch_ib(&ComputeDispatchDesc {
            code_va: GpuVa::new(0x0001_0000_0100),
            pgm_rsrc1: loaded.descriptor.compute_pgm_rsrc1,
            pgm_rsrc2: loaded.descriptor.compute_pgm_rsrc2,
            total_lds_bytes: loaded.descriptor.group_segment_fixed_size,
            user_sgprs: &user_sgprs,
            grid_dim: [2, 1, 1],
            block_dim: [64, 1, 1],
        })
        .unwrap_or_else(|e| panic!("emit IB for {name}: {e:?}"));
        validate_polaris_compute_ib(pm4.as_dwords())
            .unwrap_or_else(|e| panic!("validate PM4 IB for {name}: {e:?}"));
    }

    let bitops_ptx = r#"
.version 7.0
.target sm_61
.address_size 64
.visible .entry bitops_all_kernel(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<8>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra L_EXIT;
    mad.wide.u32 %rd3, %r2, 8, %rd1;
    mad.wide.u32 %rd4, %r2, 8, %rd2;
    ld.global.u64 %rd5, [%rd3];
    cvt.u32.u64 %r3, %rd5;
    popc.b32 %r4, %r3;
    popc.b64 %r5, %rd5;
    clz.b32 %r6, %r3;
    clz.b64 %r7, %rd5;
    brev.b32 %r8, %r3;
    brev.b64 %rd6, %rd5;
    bfe.s32 %r9, %r8, 5, 11;
    bfe.s64 %rd7, %rd6, 13, 19;
    bfi.b32 %r10, %r9, %r4, 4, 8;
    bfi.b64 %rd6, %rd7, %rd6, 7, 17;
    prmt.b32 %r11, %r10, %r6, 0x9810;
    add.u32 %r11, %r11, %r5;
    add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd6, %rd6, %rd7;
    st.global.u64 [%rd4], %rd6;
L_EXIT:
    exit;
}
"#;
    let compiled_bit = compile_ptx_to_gfx803(bitops_ptx).expect("bitops_all_kernel gfx803");
    let loaded_bit = compiled_bit
        .code_object
        .kernels
        .get("bitops_all_kernel")
        .expect("bitops_all_kernel descriptor");
    assert_eq!(loaded_bit.descriptor.private_segment_fixed_size, 0);
    assert_eq!(loaded_bit.descriptor.compute_pgm_rsrc2 & 1, 0);
}

#[test]
fn phase4_constructs_compile_to_valid_gfx803_elf64() {
    let ptx = r#"
.version 7.8
.target sm_61
.address_size 64

.visible .global .align 8 .u32 g_tbl[4] = {11, -22, 33, 44};
.const .align 4 .f32 c_scale[2] = {0.5, 2.0};
.extern .shared .align 16 .b8 dyn_smem[];
.extern .func (.param .b32 func_retval0) vprintf (.param .b64 fmt, .param .b64 val);

.visible .entry phase4_all_features(
    .param .u64 p_out,
    .param .u32 p_h2_a,
    .param .u32 p_h2_b,
    .param .f32 p_fx,
    .param .f64 p_dx
)
{
    .shared .align 4 .u32 stat_s[8];
    .reg .u64 %rd<8>;
    .reg .u32 %r<10>;
    .reg .u16 %rs<4>;
    .reg .f32 %f<4>;
    .reg .f64 %fd<4>;
    .reg .pred %p<6>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [p_h2_a];
    ld.param.u32 %r2, [p_h2_b];
    ld.param.f32 %f1, [p_fx];
    ld.param.f64 %fd1, [p_dx];

    mov.u64 %rd2, g_tbl;
    ld.global.s32 %r3, [%rd2+4];
    ld.const.f32 %f2, [c_scale+4];

    add.f16x2 %r4, %r1, %r2;
    mul.f16x2 %r5, %r4, %r1;
    mov.b32 {%rs1, %rs2}, %r5;
    cvt.s32.s16 %r6, %rs1;
    mov.b64 %rd3, {%r5, %r6};
    mul.hi.u64 %rd4, %rd3, 0x100000001;

    setp.ltu.f32 %p1, %f1, %f2;
    setp.neu.and.f32 %p2, %f1, %f2, %p1;
    cvt.rni.f64.f64 %fd2, %fd1;
    rcp.rn.f64 %fd3, %fd2;
    setp.nan.f64 %p3, %fd2, %fd3;
    or.pred %p4, %p2, %p3;
    bar.red.and.pred %p5, 0, %p4;
    selp.u32 %r7, 1, 0, %p5;

    mov.u32 %r8, %tid.x;
    shl.b32 %r9, %r8, 2;
    mov.u32 %r4, stat_s;
    add.u32 %r4, %r4, %r9;
    st.shared.u32 [%r4], %r7;
    bar.sync 0;

    @%p3 bra L_TRAP;
    add.s32 %r3, %r3, %r6;
    cvt.u64.s32 %rd5, %r3;
    add.u64 %rd6, %rd4, %rd5;
    st.global.u64 [%rd1], %rd6;
    ret;
L_TRAP:
    {
        .param .b64 pa;
        .param .b64 pb;
        .param .b32 pr;
        st.param.b64 [pa+0], 0;
        st.param.b64 [pb+0], 0;
        call.uni (pr), vprintf, (pa, pb);
    }
    trap;
}
"#;
    let (module, llvm_ir) = amdrive_ptx::compile_ptx_to_llvm_ir(ptx).expect("Phase IV LLVM IR");
    assert_eq!(module.kernels.len(), 1);
    let gcn_asm = amdrive_llvm::compile_llvm_ir_to_gfx803_asm(&llvm_ir)
        .expect("Phase IV constructs gfx803 GCN asm");
    let (elf_obj, elf_info) = amdrive_llvm::compile_llvm_ir_to_gfx803_object(&llvm_ir)
        .expect("Phase IV constructs gfx803 ELF64");
    assert_eq!(elf_info.e_machine, 224);
    assert!(!elf_obj.is_empty());
    assert!(gcn_asm.contains("s_barrier"));
    assert!(gcn_asm.contains("g_tbl"));

    // Verify self-contained Phase IV features also pass full LoadedCodeObject zero-reloc extraction
    let self_contained_ptx = r#"
.version 7.8
.target sm_61
.address_size 64
.extern .func (.param .b32 func_retval0) vprintf (.param .b64 fmt, .param .b64 val);

.visible .entry phase4_self_contained(
    .param .u64 p_out,
    .param .u32 p_h2_a,
    .param .u32 p_h2_b,
    .param .f32 p_fx,
    .param .f64 p_dx
)
{
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .u16 %rs<4>;
    .reg .f32 %f<2>;
    .reg .f64 %fd<4>;
    .reg .pred %p<6>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [p_h2_a];
    ld.param.u32 %r2, [p_h2_b];
    ld.param.f32 %f1, [p_fx];
    ld.param.f64 %fd1, [p_dx];

    add.f16x2 %r4, %r1, %r2;
    mul.f16x2 %r5, %r4, %r1;
    mov.b32 {%rs1, %rs2}, %r5;
    cvt.s32.s16 %r6, %rs1;
    mov.b64 %rd3, {%r5, %r6};
    mul.hi.u64 %rd4, %rd3, 0x100000001;

    setp.ltu.f32 %p1, %f1, 1.5;
    setp.neu.and.f32 %p2, %f1, 0.0, %p1;
    cvt.rni.f64.f64 %fd2, %fd1;
    rcp.rn.f64 %fd3, %fd2;
    setp.nan.f64 %p3, %fd2, %fd3;
    bar.red.and.pred %p4, 0, %p2;
    selp.u64 %rd5, 1, 0, %p4;
    add.u64 %rd6, %rd4, %rd5;
    @%p3 bra L_BAD;
    st.global.u64 [%rd1], %rd6;
    ret;
L_BAD:
    {
        .param .b64 pa;
        .param .b64 pb;
        .param .b32 pr;
        st.param.b64 [pa+0], 0;
        st.param.b64 [pb+0], 0;
        call.uni (pr), vprintf, (pa, pb);
    }
    trap;
}
"#;
    let compiled =
        compile_ptx_to_gfx803(self_contained_ptx).expect("self-contained LoadedCodeObject");
    assert_eq!(compiled.elf_info.e_machine, 224);
    assert!(
        compiled
            .code_object
            .kernels
            .contains_key("phase4_self_contained")
    );
}
