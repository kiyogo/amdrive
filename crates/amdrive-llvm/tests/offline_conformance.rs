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
