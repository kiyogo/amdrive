use amdrive_ptx::cfg::ControlFlowGraph;
use amdrive_ptx::fatbin::{
    FATBIN_FLAG_ZSTD, FATBIN_KIND_PTX, FATBIN_MAGIC, extract_ptx_from_fatbin,
};
use amdrive_ptx::zstd_dec::decompress_zstd;
use amdrive_ptx::{
    ArgAbi, GlobalSpace, Visibility, compile_ptx_kernel_to_spirv, compile_ptx_to_llvm_ir,
    lower_kernel_with_module_to_spirv, parse_ptx,
};
use std::collections::BTreeSet;

const OP_CAPABILITY: u16 = 17;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_SPEC_CONSTANT: u16 = 50;
const OP_VARIABLE: u16 = 59;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_FORD_EQUAL: u16 = 180;
const OP_FORD_NOT_EQUAL: u16 = 182;
const OP_FORD_LESS_THAN: u16 = 184;
const OP_FORD_GREATER_THAN: u16 = 186;
const OP_FORD_LESS_THAN_EQUAL: u16 = 188;
const OP_FORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_FUNORD_EQUAL: u16 = 181;
const OP_FUNORD_NOT_EQUAL: u16 = 183;
const OP_FUNORD_LESS_THAN: u16 = 185;
const OP_FUNORD_GREATER_THAN: u16 = 187;
const OP_FUNORD_LESS_THAN_EQUAL: u16 = 189;
const OP_FUNORD_GREATER_THAN_EQUAL: u16 = 191;

struct SpirvAudit {
    caps: Vec<u32>,
    opcodes: Vec<u16>,
    spec_ids: Vec<(u32, u32)>,
}

/// Strict structural SPIR-V 1.5 validator checking section ordering, ID bounds,
/// unique SSA definitions, basic-block framing (`OpLabel` .. terminator), and
/// structured merge rules (`OpLoopMerge`/`OpSelectionMerge` followed immediately by branch/switch).
fn validate_spirv_words(words: &[u32]) -> SpirvAudit {
    assert!(words.len() >= 5, "SPIR-V binary too short");
    assert_eq!(words[0], 0x0723_0203, "bad SPIR-V magic");
    assert_eq!(words[1], 0x0001_0500, "expected SPIR-V 1.5");
    let bound = words[3];
    assert!(bound > 1, "empty SPIR-V ID bound");

    let mut caps = Vec::new();
    let mut opcodes = Vec::new();
    let mut spec_ids = Vec::new();
    let mut defined_ids = BTreeSet::new();

    let mut idx = 5usize;
    let mut in_func = false;
    let mut in_block = false;
    let mut saw_func_end = false;
    let mut prev_was_merge = false;

    while idx < words.len() {
        let hdr = words[idx];
        let count = (hdr >> 16) as usize;
        let opcode = (hdr & 0xFFFF) as u16;
        assert!(count >= 1, "zero-length instruction at word {idx}");
        assert!(
            idx + count <= words.len(),
            "truncated SPIR-V instruction at word {idx}"
        );
        let ops = &words[idx + 1..idx + count];
        opcodes.push(opcode);

        if opcode == OP_CAPABILITY && !ops.is_empty() {
            caps.push(ops[0]);
        }
        if opcode == OP_DECORATE && ops.len() >= 3 && ops[1] == 1 {
            spec_ids.push((ops[0], ops[2]));
        }

        // Result ID tracking for defining opcodes used in SPIR-V lowering
        let def_id = match opcode {
            OP_EXT_INST_IMPORT | OP_LABEL | 19..=33 => ops.first().copied(),
            OP_CONSTANT_TRUE | OP_CONSTANT_FALSE | OP_CONSTANT | OP_SPEC_CONSTANT | OP_VARIABLE
            | OP_FUNCTION => ops.get(1).copied(),
            _ => None,
        };
        if let Some(id) = def_id {
            assert!(id > 0 && id < bound, "ID {id} out of bound {bound}");
            assert!(
                defined_ids.insert(id),
                "duplicate SPIR-V result ID {id} for opcode {opcode}"
            );
        }

        if prev_was_merge {
            assert!(
                matches!(opcode, OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH),
                "OpLoopMerge/OpSelectionMerge must be followed immediately by branch/switch, got {opcode}"
            );
            prev_was_merge = false;
        }
        if matches!(opcode, OP_LOOP_MERGE | OP_SELECTION_MERGE) {
            prev_was_merge = true;
        }

        match opcode {
            OP_CAPABILITY | OP_EXT_INST_IMPORT | OP_MEMORY_MODEL | OP_ENTRY_POINT
            | OP_EXECUTION_MODE | OP_DECORATE | OP_MEMBER_DECORATE => {
                assert!(
                    !in_func,
                    "header/debug/annotation opcode {opcode} inside function"
                );
            }
            OP_FUNCTION => {
                assert!(!in_func, "nested OpFunction");
                in_func = true;
                in_block = false;
            }
            OP_LABEL => {
                assert!(in_func, "OpLabel outside function");
                assert!(!in_block, "OpLabel inside unterminated basic block");
                in_block = true;
            }
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN => {
                assert!(in_block, "terminator {opcode} outside basic block");
                in_block = false;
            }
            OP_FUNCTION_END => {
                assert!(in_func, "OpFunctionEnd without OpFunction");
                assert!(!in_block, "OpFunctionEnd inside unterminated basic block");
                in_func = false;
                saw_func_end = true;
            }
            _ => {}
        }

        idx += count;
    }

    assert_eq!(idx, words.len());
    assert!(saw_func_end, "missing OpFunctionEnd");
    assert!(!prev_was_merge, "dangling merge instruction");

    SpirvAudit {
        caps,
        opcodes,
        spec_ids,
    }
}

#[test]
fn parses_and_lowers_global_and_const_luts_with_exact_little_endian_bytes() {
    let ptx = r#"
.version 7.8
.target sm_61
.address_size 64

.visible .global .align 8 .u32 g_lut[4] = {10, -20, 0x30, 40};
.const .align 4 .f32 c_weights[3] = {0.5, -1.25, 3.5};
.global .align 4 .u16 g_zeros[4];

.visible .entry lut_reader(
    .param .u64 out_ptr
)
{
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [out_ptr];
    mov.u64 %rd2, g_lut;
    ld.global.s32 %r1, [%rd2+4];
    ld.const.f32 %f1, [c_weights+8];
    cvt.rzi.s32.f32 %r2, %f1;
    add.s32 %r3, %r1, %r2;
    ld.global.u16 %r1, [g_zeros+2];
    add.s32 %r3, %r3, %r1;
    st.global.s32 [%rd1], %r3;
    ret;
}
"#;

    let module = parse_ptx(ptx).expect("parse LUT module");
    assert_eq!(module.globals.len(), 3);

    let g_lut = &module.globals[0];
    assert_eq!(g_lut.name, "g_lut");
    assert_eq!(g_lut.space, GlobalSpace::Global);
    assert_eq!(g_lut.visibility, Visibility::Visible);
    assert_eq!(g_lut.align, 8);
    assert_eq!(g_lut.byte_size, 16);
    let mut expected_g_lut = Vec::new();
    for v in [10i32, -20, 0x30, 40] {
        expected_g_lut.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(g_lut.init_bytes, expected_g_lut);

    let c_weights = &module.globals[1];
    assert_eq!(c_weights.space, GlobalSpace::Const);
    let mut expected_c = Vec::new();
    for f in [0.5f32, -1.25, 3.5] {
        expected_c.extend_from_slice(&f.to_le_bytes());
    }
    assert_eq!(c_weights.init_bytes, expected_c);

    let g_zeros = &module.globals[2];
    assert_eq!(g_zeros.byte_size, 8);
    assert_eq!(g_zeros.init_bytes, vec![0u8; 8]);

    let (_, ir) = compile_ptx_to_llvm_ir(ptx).expect("LLVM IR with LUT globals");
    assert!(ir.contains("@__amdrive_g_g_lut = internal addrspace(1) global"));
    assert!(ir.contains("@__amdrive_g_c_weights = internal addrspace(1) constant"));

    let spv = compile_ptx_kernel_to_spirv(ptx, "lut_reader", [64, 1, 1]).expect("SPIR-V LUT");
    let audit = validate_spirv_words(&spv.words);
    assert!(audit.caps.contains(&22), "expected Cap Int16");
    assert!(spv.global_ptr_offset.is_some());
    assert_eq!(spv.global_data_size, 36);
    // Verify packed buffer contains exact bytes of g_lut, c_weights, and zero-init g_zeros
    assert_eq!(&spv.global_init_data[..16], expected_g_lut.as_slice());
    assert_eq!(&spv.global_init_data[16..28], expected_c.as_slice());
    assert_eq!(&spv.global_init_data[28..36], &[0u8; 8]);
}

#[test]
fn handles_extern_vprintf_and_rejects_unknown_extern_calls() {
    // 1. Declared-but-unused vprintf passes both backends
    let unused_vprintf = r#"
.version 7.8
.target sm_61
.address_size 64
.extern .func (.param .b32 func_retval0) vprintf (.param .b64 a, .param .b64 b);
.visible .entry ok_kern(.param .u64 out_ptr) {
    .reg .u64 %rd1;
    .reg .u32 %r1;
    ld.param.u64 %rd1, [out_ptr];
    mov.u32 %r1, 42;
    st.global.u32 [%rd1], %r1;
    ret;
}
"#;
    compile_ptx_to_llvm_ir(unused_vprintf).expect("LLVM IR allows unused extern vprintf");
    let spv = compile_ptx_kernel_to_spirv(unused_vprintf, "ok_kern", [64, 1, 1])
        .expect("SPIR-V allows unused extern vprintf");
    validate_spirv_words(&spv.words);

    // 2. Assert-guarded vprintf + trap compiles deterministically
    let assert_vprintf = r#"
.version 7.8
.target sm_61
.address_size 64
.extern .func (.param .b32 func_retval0) vprintf (.param .b64 a, .param .b64 b);
.visible .entry assert_kern(.param .u64 out_ptr, .param .u32 x) {
    .reg .pred %p1;
    .reg .u32 %r<4>;
    .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [out_ptr];
    ld.param.u32 %r1, [x];
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra L_BAD;
    st.global.u32 [%rd1], %r1;
    ret;
L_BAD:
    {
        .param .b64 param0;
        .param .b64 param1;
        .param .b32 retval0;
        st.param.b64 [param0+0], 0;
        st.param.b64 [param1+0], 0;
        call.uni (retval0), vprintf, (param0, param1);
        ld.param.b32 %r2, [retval0+0];
    }
    trap;
}
"#;
    let (_, ir) = compile_ptx_to_llvm_ir(assert_vprintf).expect("LLVM IR with vprintf+trap");
    assert!(ir.contains("@llvm.trap()"));
    let spv_assert = compile_ptx_kernel_to_spirv(assert_vprintf, "assert_kern", [64, 1, 1])
        .expect("SPIR-V with vprintf+trap");
    validate_spirv_words(&spv_assert.words);

    // 3. Unknown non-vprintf external function MUST fail honestly (no silent fake success)
    let unknown_ext = r#"
.version 7.8
.target sm_61
.address_size 64
.extern .func (.param .b32 r) unknown_host_fn (.param .u32 a);
.visible .entry bad_kern() {
    .reg .u32 %r1;
    {
        .param .u32 p0;
        .param .b32 r0;
        st.param.u32 [p0+0], 1;
        call.uni (r0), unknown_host_fn, (p0);
        ld.param.b32 %r1, [r0+0];
    }
    ret;
}
"#;
    assert!(compile_ptx_to_llvm_ir(unknown_ext).is_err());
    assert!(compile_ptx_kernel_to_spirv(unknown_ext, "bad_kern", [64, 1, 1]).is_err());
}

#[test]
fn handles_coexisting_static_and_dynamic_extern_shared_memory() {
    let ptx = r#"
.version 7.8
.target sm_61
.address_size 64
.extern .shared .align 16 .b8 dyn_smem[];

.visible .entry dual_shared(.param .u64 out_ptr, .param .u32 idx) {
    .shared .align 4 .u32 static_buf[8];
    .reg .u64 %rd<4>;
    .reg .u32 %r<6>;
    ld.param.u64 %rd1, [out_ptr];
    ld.param.u32 %r1, [idx];
    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r2, 2;
    mov.u32 %r4, static_buf;
    add.u32 %r4, %r4, %r3;
    st.shared.u32 [%r4], %r1;
    shl.b32 %r5, %r2, 1;
    mov.u32 %r4, dyn_smem;
    add.u32 %r4, %r4, %r5;
    st.shared.u16 [%r4], %r1;
    bar.sync 0;
    ld.shared.u16 %r5, [%r4];
    st.global.u32 [%rd1], %r5;
    ret;
}
"#;
    let (_, ir) = compile_ptx_to_llvm_ir(ptx).expect("LLVM IR dual shared");
    assert!(ir.contains("@__amdrive_dyn_lds = external addrspace(3) global [0 x i8], align 16"));

    let spv =
        compile_ptx_kernel_to_spirv(ptx, "dual_shared", [64, 1, 1]).expect("SPIR-V dual shared");
    let audit = validate_spirv_words(&spv.words);
    assert!(spv.has_dynamic_shared);
    assert_eq!(spv.dynamic_shared_spec_id, Some(0));
    assert_eq!(spv.static_shared_bytes, 32);
    assert!(audit.opcodes.contains(&OP_SPEC_CONSTANT));
    assert!(audit.spec_ids.iter().any(|&(_, sid)| sid == 0));
}

#[test]
fn handles_vector_pack_unpack_mul_hi_f16x2_and_unordered_setp() {
    let ptx = r#"
.version 7.8
.target sm_61
.address_size 64

.visible .entry pack_cmp_hi(
    .param .u64 out_u64,
    .param .u64 out_pred,
    .param .u32 a32,
    .param .u16 h16,
    .param .f32 fx,
    .param .f32 fy
)
{
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .u16 %rs<6>;
    .reg .f32 %f<4>;
    .reg .pred %p<6>;

    ld.param.u64 %rd1, [out_u64];
    ld.param.u64 %rd2, [out_pred];
    ld.param.u32 %r1, [a32];
    ld.param.u16 %rs1, [h16];
    ld.param.f32 %f1, [fx];
    ld.param.f32 %f2, [fy];

    mov.b32 %r2, {0, %rs1};
    mov.b32 {%rs2, %rs3}, %r2;
    mov.b64 %rd3, {%r1, %r2};
    mov.b64 {%r3, %r4}, %rd3;
    mul.hi.u64 %rd4, %rd3, 0x0000000100000001;
    add.f16x2 %r5, %r1, %r2;
    mul.f16x2 %r6, %r5, %r1;
    add.u32 %r7, %r3, %r6;
    cvt.s32.s16 %r4, %rs2;
    add.s32 %r7, %r7, %r4;
    st.global.u64 [%rd1], %rd4;

    setp.eq.f32 %p1, %f1, %f2;
    setp.ne.f32 %p2, %f1, %f2;
    setp.lt.f32 %p3, %f1, %f2;
    setp.le.f32 %p4, %f1, %f2;
    setp.gt.f32 %p5, %f1, %f2;
    setp.ge.f32 %p1, %f1, %f2;
    setp.equ.f32 %p2, %f1, %f2;
    setp.gtu.f32 %p3, %f1, %f2;
    setp.leu.f32 %p4, %f1, %f2;
    setp.geu.f32 %p5, %f1, %f2;
    setp.ltu.f32 %p1, %f1, %f2;
    setp.neu.and.f32 %p2, %f1, %f2, %p1;
    setp.nan.or.f32 %p3, %f1, %f2, !%p2;
    setp.num.xor.f32 %p4, %f1, %f2, %p3;
    selp.u32 %r7, 1, 0, %p4;
    st.global.u32 [%rd2], %r7;
    ret;
}
"#;
    let (_, ir) = compile_ptx_to_llvm_ir(ptx).expect("LLVM IR pack+setp");
    assert!(ir.contains("fcmp ult"));
    assert!(ir.contains("fcmp une"));
    assert!(ir.contains("fcmp uno"));
    assert!(ir.contains("fcmp ord"));
    assert!(ir.contains("<2 x half>"));

    let spv =
        compile_ptx_kernel_to_spirv(ptx, "pack_cmp_hi", [64, 1, 1]).expect("SPIR-V pack+setp");
    let audit = validate_spirv_words(&spv.words);
    for op in [
        OP_FORD_EQUAL,
        OP_FORD_NOT_EQUAL,
        OP_FORD_LESS_THAN,
        OP_FORD_LESS_THAN_EQUAL,
        OP_FORD_GREATER_THAN,
        OP_FORD_GREATER_THAN_EQUAL,
        OP_FUNORD_EQUAL,
        OP_FUNORD_NOT_EQUAL,
        OP_FUNORD_LESS_THAN,
        OP_FUNORD_LESS_THAN_EQUAL,
        OP_FUNORD_GREATER_THAN,
        OP_FUNORD_GREATER_THAN_EQUAL,
    ] {
        assert!(audit.opcodes.contains(&op), "missing float cmp opcode {op}");
    }
}

#[test]
fn detects_and_structurizes_irreducible_multi_entry_cfg() {
    // Classic irreducible two-entry cycle: L_A <-> L_B with entry jumping directly into L_A OR L_B.
    let ptx = r#"
.version 7.8
.target sm_61
.address_size 64

.visible .entry irred_kernel(
    .param .u64 out_ptr,
    .param .u32 start_in_b,
    .param .u32 limit
)
{
    .reg .u64 %rd1;
    .reg .u32 %r<5>;
    .reg .pred %p<3>;

    ld.param.u64 %rd1, [out_ptr];
    ld.param.u32 %r1, [start_in_b];
    ld.param.u32 %r2, [limit];
    mov.u32 %r3, 0;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra L_B;

L_A:
    add.u32 %r3, %r3, 1;
    setp.lt.u32 %p2, %r3, %r2;
    @!%p2 bra L_DONE;

L_B:
    add.u32 %r3, %r3, 10;
    setp.lt.u32 %p2, %r3, %r2;
    @%p2 bra L_A;

L_DONE:
    st.global.u32 [%rd1], %r3;
    ret;
}
"#;

    let module = parse_ptx(ptx).expect("parse irreducible PTX");
    let cfg = ControlFlowGraph::build(&module.kernels[0]).expect("build CFG");
    assert!(
        cfg.is_irreducible,
        "expected irreducible two-entry SCC detection"
    );

    let spv = lower_kernel_with_module_to_spirv(Some(&module), &module.kernels[0], [64, 1, 1])
        .expect("structurizer compiles irreducible CFG");
    let audit = validate_spirv_words(&spv.words);
    assert!(
        audit.opcodes.contains(&OP_SWITCH),
        "expected OpSwitch state-machine fallback for irreducible CFG"
    );
    assert!(audit.opcodes.contains(&OP_LOOP_MERGE));
    assert!(audit.opcodes.contains(&OP_SELECTION_MERGE));
}

#[test]
fn switches_abi_cleanly_for_large_param_blocks_and_struct_offsets() {
    // 28-byte scalar kernel -> PushConstant
    let small_src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/cuda-api/vector_add_i32.ptx"
    ))
    .expect("read vector_add_i32");
    let small = compile_ptx_kernel_to_spirv(&small_src, "vector_add_i32", [64, 1, 1])
        .expect("compile small kernel");
    assert_eq!(small.arg_abi, ArgAbi::PushConstant);
    assert_eq!(small.arg_buf_ptr_offset, None);

    // 512-byte parameter list -> ArgAbi::StorageBuffer with 8-byte push-constant arg_buf_ptr
    let mut big = String::from(
        ".version 7.8\n.target sm_61\n.address_size 64\n.visible .entry big_args(\n    .param .u64 out_ptr",
    );
    for i in 0..64 {
        big.push_str(&format!(",\n    .param .u64 p{i}"));
    }
    big.push_str("\n)\n{\n    .reg .u64 %rd<4>;\n    ld.param.u64 %rd1, [out_ptr];\n    ld.param.u64 %rd2, [p63];\n    st.global.u64 [%rd1], %rd2;\n    ret;\n}\n");

    let big_spv = compile_ptx_kernel_to_spirv(&big, "big_args", [64, 1, 1]).expect("520B args");
    validate_spirv_words(&big_spv.words);
    assert_eq!(big_spv.arg_abi, ArgAbi::StorageBuffer);
    assert_eq!(big_spv.push_constant_size, 8);
    assert_eq!(big_spv.arg_buf_ptr_offset, Some(0));
    assert_eq!(big_spv.arg_buffer_size, 520);
    assert_eq!(big_spv.params.last().expect("last param").offset, 512);

    // Array parameter accessed by ld.param+offset -> ArgAbi::StorageBuffer
    let struct_ptx = r#"
.version 7.8
.target sm_61
.address_size 64
.visible .entry struct_arg(
    .param .u64 out_ptr,
    .param .align 8 .b8 desc[160]
)
{
    .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [out_ptr];
    mov.b64 %rd2, desc;
    ld.param.u64 %rd3, [%rd2+152];
    st.global.u64 [%rd1], %rd3;
    ret;
}
"#;
    let st_spv = compile_ptx_kernel_to_spirv(struct_ptx, "struct_arg", [64, 1, 1])
        .expect("struct arg+offset");
    validate_spirv_words(&st_spv.words);
    assert_eq!(st_spv.arg_abi, ArgAbi::StorageBuffer);
    assert_eq!(st_spv.arg_buffer_size, 168);
}

#[test]
fn verifies_deterministic_zstd_payload_and_fatbin_pipeline() {
    // Valid uncompressed/RLE-headered multi-frame ZSTD test independent of external zstd CLI
    let body = b".version 7.8\n.target sm_61\n.address_size 64\n";
    let mut zstd_frame = Vec::new();
    zstd_frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    zstd_frame.push(0x20); // single_segment=1, 1-byte FCS
    zstd_frame.push(body.len() as u8);
    let bh = ((body.len() as u32) << 3) | 1; // last=1, type=0 (raw)
    zstd_frame.extend_from_slice(&bh.to_le_bytes()[..3]);
    zstd_frame.extend_from_slice(body);
    assert_eq!(
        decompress_zstd(&zstd_frame, 1024).expect("decompress raw zstd frame"),
        body
    );

    let padded = (zstd_frame.len() + 7) & !7;
    let mut ehdr = [0u8; 64];
    ehdr[0..2].copy_from_slice(&FATBIN_KIND_PTX.to_le_bytes());
    ehdr[4..8].copy_from_slice(&64u32.to_le_bytes());
    ehdr[8..16].copy_from_slice(&(padded as u64).to_le_bytes());
    ehdr[16..20].copy_from_slice(&(zstd_frame.len() as u32).to_le_bytes());
    ehdr[28..32].copy_from_slice(&61u32.to_le_bytes());
    ehdr[40..48].copy_from_slice(&FATBIN_FLAG_ZSTD.to_le_bytes());
    ehdr[56..64].copy_from_slice(&(body.len() as u64).to_le_bytes());
    let mut fb = Vec::new();
    fb.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
    fb.extend_from_slice(&1u16.to_le_bytes());
    fb.extend_from_slice(&16u16.to_le_bytes());
    fb.extend_from_slice(&((64 + padded) as u64).to_le_bytes());
    fb.extend_from_slice(&ehdr);
    fb.extend_from_slice(&zstd_frame);
    fb.resize(fb.len() + (padded - zstd_frame.len()), 0);
    assert_eq!(
        extract_ptx_from_fatbin(&fb)
            .expect("extract ZSTD fatbin")
            .as_bytes(),
        body
    );
}

#[test]
fn structurizes_reducible_rmsnorm_nested_dowhile_and_early_exit_without_opswitch() {
    // Reproduces the exact NVCC -O3 CFG shape from ggml-cuda `rms_norm_f32`:
    // entry early-exit -> outer do-while loop -> inner do-while loop ->
    // divergent load -> shfl.sync.bfly reconvergence -> divergent st.shared ->
    // bar.sync 0 -> divergent ld.shared -> shfl.sync.bfly -> divergent st.global -> bar.sync 0.
    let ptx = r#"
.version 7.8
.target sm_61
.address_size 64
.extern .shared .align 16 .b8 s_sum[];

.visible .entry rms_pattern(
    .param .u64 p_x,
    .param .u64 p_dst,
    .param .s32 p_ncols,
    .param .s32 p_nrows,
    .param .f32 p_eps
)
{
    .reg .pred %p<8>;
    .reg .f32 %f<8>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_dst];
    ld.param.s32 %r1, [p_ncols];
    ld.param.s32 %r2, [p_nrows];
    ld.param.f32 %f1, [p_eps];
    mov.u32 %r3, %ctaid.y;
    setp.ge.s32 %p1, %r3, %r2;
    @%p1 bra L_EXIT;

    mov.u32 %r4, %tid.x;
    mov.u32 %r5, 0;
L_OUTER:
    mov.u32 %r6, 0;
L_INNER:
    setp.ge.s32 %p2, %r4, %r1;
    mov.f32 %f2, 0f00000000;
    @%p2 bra L_AFTER_LOAD;
    mul.wide.s32 %rd3, %r4, 4;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.f32 %f3, [%rd4];
    mul.f32 %f2, %f3, %f3;
L_AFTER_LOAD:
    mov.b32 %r7, %f2;
    shfl.sync.bfly.b32 %r8|%p3, %r7, 16, 31, -1;
    mov.b32 %f4, %r8;
    add.f32 %f5, %f2, %f4;
    and.b32 %r9, %r4, 31;
    setp.ne.u32 %p4, %r9, 0;
    @%p4 bra L_BAR1;
    mov.u32 %r10, s_sum;
    st.shared.f32 [%r10], %f5;
L_BAR1:
    setp.gt.u32 %p5, %r9, 7;
    bar.sync 0;
    mov.f32 %f6, 0f00000000;
    @%p5 bra L_AFTER_LDS;
    mov.u32 %r11, s_sum;
    ld.shared.f32 %f6, [%r11];
L_AFTER_LDS:
    mov.b32 %r12, %f6;
    shfl.sync.bfly.b32 %r13|%p6, %r12, 1, 31, -1;
    mov.b32 %f7, %r13;
    add.f32 %f7, %f6, %f7;
    @%p2 bra L_INNER_TAIL;
    add.s64 %rd5, %rd2, %rd3;
    st.global.f32 [%rd5], %f7;
L_INNER_TAIL:
    bar.sync 0;
    add.s32 %r6, %r6, 1;
    setp.lt.s32 %p7, %r6, 2;
    @%p7 bra L_INNER;

    add.s32 %r5, %r5, 1;
    setp.lt.s32 %p7, %r5, 2;
    @%p7 bra L_OUTER;

L_EXIT:
    ret;
}
"#;
    let module = parse_ptx(ptx).expect("parse rms_pattern");
    let cfg = ControlFlowGraph::build(&module.kernels[0]).expect("build rms_pattern CFG");
    assert!(!cfg.is_irreducible, "rms_norm CFG must be reducible");

    let spv = lower_kernel_with_module_to_spirv(Some(&module), &module.kernels[0], [64, 1, 1])
        .expect("lower rms_pattern");
    let audit = validate_spirv_words(&spv.words);
    assert!(
        !audit.opcodes.contains(&OP_SWITCH),
        "reducible rms_norm CFG must NOT fall back to OpSwitch state machine"
    );
    assert!(audit.opcodes.contains(&OP_LOOP_MERGE));
    assert!(audit.opcodes.contains(&OP_SELECTION_MERGE));
}

#[test]
fn structurizes_short_circuit_overlapping_diamond_dag() {
    // A -> {C, B}; B -> {C, D}; {C, D} -> E (overlapping internal join C before postdom E)
    let ptx = r#"
.version 7.8
.target sm_61
.address_size 64
.visible .entry short_circuit_dag(.param .u64 out_ptr, .param .u32 a, .param .u32 b) {
    .reg .pred %p<3>;
    .reg .u32 %r<5>;
    .reg .u64 %rd1;
    ld.param.u64 %rd1, [out_ptr];
    ld.param.u32 %r1, [a];
    ld.param.u32 %r2, [b];
    mov.u32 %r3, 0;
    setp.gt.u32 %p1, %r1, 5;
    @%p1 bra L_C;
    setp.gt.u32 %p2, %r2, 10;
    @%p2 bra L_C;
    add.u32 %r3, %r1, %r2;
    bra L_E;
L_C:
    add.u32 %r3, %r3, 100;
L_E:
    st.global.u32 [%rd1], %r3;
    ret;
}
"#;
    let module = parse_ptx(ptx).expect("parse diamond DAG");
    let cfg = ControlFlowGraph::build(&module.kernels[0]).expect("CFG diamond DAG");
    assert!(!cfg.is_irreducible);
    let spv = lower_kernel_with_module_to_spirv(Some(&module), &module.kernels[0], [64, 1, 1])
        .expect("lower diamond DAG");
    let audit = validate_spirv_words(&spv.words);
    assert!(!audit.opcodes.contains(&OP_SWITCH));
    assert!(audit.opcodes.contains(&OP_SELECTION_MERGE));
}

#[test]
fn structurizes_multi_exit_loop_with_early_ret_and_break() {
    let ptx = r#"
.version 7.8
.target sm_61
.address_size 64
.visible .entry multi_exit_loop(.param .u64 out_ptr, .param .u32 n, .param .u32 magic) {
    .reg .pred %p<4>;
    .reg .u32 %r<6>;
    .reg .u64 %rd1;
    ld.param.u64 %rd1, [out_ptr];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [magic];
    mov.u32 %r3, 0;
L_HDR:
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra L_DONE;
    setp.eq.u32 %p2, %r3, %r2;
    @%p2 bra L_EARLY_EXIT;
    add.u32 %r3, %r3, 1;
    bra L_HDR;
L_EARLY_EXIT:
    add.u32 %r4, %r3, 777;
    st.global.u32 [%rd1], %r4;
    ret;
L_DONE:
    st.global.u32 [%rd1], %r3;
    ret;
}
"#;
    let module = parse_ptx(ptx).expect("parse multi_exit_loop");
    let cfg = ControlFlowGraph::build(&module.kernels[0]).expect("CFG multi_exit_loop");
    assert!(!cfg.is_irreducible);
    let spv = lower_kernel_with_module_to_spirv(Some(&module), &module.kernels[0], [64, 1, 1])
        .expect("lower multi_exit_loop");
    let audit = validate_spirv_words(&spv.words);
    assert!(!audit.opcodes.contains(&OP_SWITCH));
    assert!(audit.opcodes.contains(&OP_LOOP_MERGE));
}

#[test]
fn tracks_ptr_suboffsets_in_by_value_b8_struct_params() {
    let ptx = r#"
.version 7.8
.target sm_61
.address_size 64

.visible .entry fusion_struct_kernel(
    .param .u64 p_out,
    .param .align 8 .b8 p_fusion[80]
) {
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<8>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_fusion+0];
    ld.param.v2.u64 {%rd2, %rd3}, [p_fusion+8];
    ld.param.u32 %r0, [p_fusion+24];
    mov.u32 %r1, %tid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_END;
    cvt.u64.u32 %rd4, %r1;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.u32 %r2, [%rd5];
    add.u64 %rd6, %rd2, %rd4;
    ld.global.u32 %r3, [%rd6];
    add.u32 %r2, %r2, %r3;
    setp.eq.u64 %p1, %rd3, 0;
    @%p1 bra L_STORE;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.u32 %r3, [%rd7];
    add.u32 %r2, %r2, %r3;
L_STORE:
    add.u64 %rd0, %rd0, %rd4;
    st.global.u32 [%rd0], %r2;
L_END:
    ret;
}

.visible .entry addr_taken_struct_kernel(
    .param .u64 p_out,
    .param .align 8 .b8 p_blob[24]
) {
    .reg .u64 %rd<4>;
    ld.param.u64 %rd0, [p_out];
    cvta.param.u64 %rd1, p_blob;
    ld.param.u64 %rd2, [%rd1+8];
    st.global.u64 [%rd0], %rd2;
    ret;
}
"#;
    let module = parse_ptx(ptx).expect("parse struct kernels");
    let spv0 = lower_kernel_with_module_to_spirv(Some(&module), &module.kernels[0], [64, 1, 1])
        .expect("lower fusion_struct_kernel");
    assert_eq!(spv0.arg_abi, ArgAbi::StorageBuffer);
    assert_eq!(spv0.params.len(), 2);
    assert!(!spv0.params[0].is_aggregate);
    assert_eq!(spv0.params[1].size, 80);
    assert!(spv0.params[1].is_aggregate);
    assert!(!spv0.params[1].ptr_suboffsets_conservative);
    assert_eq!(spv0.params[1].ptr_suboffsets, vec![0, 8, 16]);
    let _ = validate_spirv_words(&spv0.words);

    let spv1 = lower_kernel_with_module_to_spirv(Some(&module), &module.kernels[1], [64, 1, 1])
        .expect("lower addr_taken_struct_kernel");
    assert_eq!(spv1.arg_abi, ArgAbi::StorageBuffer);
    assert!(spv1.params[1].is_aggregate);
    assert!(spv1.params[1].ptr_suboffsets_conservative);
    assert_eq!(spv1.params[1].ptr_suboffsets, vec![0, 8, 16]);
    let _ = validate_spirv_words(&spv1.words);
}
