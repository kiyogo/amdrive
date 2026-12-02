//! General PTX AST -> Khronos SPIR-V 1.5 (`PhysicalStorageBuffer64`) compute
//! shader compiler for `amdrive`'s SAFE Milestone A development backend
//! (Mesa RADV Vulkan 1.2+ over official Linux `amdgpu`).
//!
//! Architecture:
//! - Emits spec-compliant SPIR-V 1.5 (`0x0001_0500`) using Vulkan 1.2 core
//!   `PhysicalStorageBufferAddresses` (`VK_KHR_buffer_device_address`) + `Int64`.
//! - Global memory (`ld.global`, `st.global`) lowers directly to 64-bit hardware
//!   device pointers via `OpConvertUToPtr` -> `Block`-decorated `PhysicalStorageBuffer`
//!   accesses (`Aligned`), which Mesa RADV compiles to Polaris `flat_load`/`flat_store`.
//! - Shared memory (`.shared`, `ld.shared`, `st.shared`, `bar.sync 0`) lowers to
//!   `Workgroup` storage class + `OpControlBarrier(Workgroup, Workgroup, AcqRel|Workgroup)`,
//!   which Mesa RADV compiles to Polaris `ds_write_b32`/`ds_read_b32`/`s_barrier`.
//! - Control flow recovers structured `OpSelectionMerge` and `OpLoopMerge` regions
//!   from PTX basic blocks so barriers always execute in reconverged uniform control flow.
//! - Rejects warp-32 PTX ops and irreducible unstructured CFGs explicitly.

use crate::ast::{Instruction, KernelEntry, Operand, PtxType, Statement};
use crate::error::{PtxError, PtxResult};
use crate::parser::parse_ptx;
use std::collections::{BTreeMap, HashMap};

// SPIR-V 1.5 Header constants
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
const SPIRV_GENERATOR: u32 = 0x0000_0000;

// SPIR-V Opcodes
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_UCONVERT: u16 = 113;
const OP_SCONVERT: u16 = 114;
const OP_FCONVERT: u16 = 115;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_BITCAST: u16 = 124;
const OP_SNEGATE: u16 = 126;
const OP_FNEGATE: u16 = 127;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_ISUB: u16 = 130;
const OP_FSUB: u16 = 131;
const OP_IMUL: u16 = 132;
const OP_FMUL: u16 = 133;
const OP_UDIV: u16 = 134;
const OP_SDIV: u16 = 135;
const OP_FDIV: u16 = 136;
const OP_UMOD: u16 = 137;
const OP_SREM: u16 = 138;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_IEQUAL: u16 = 170;
const OP_INOT_EQUAL: u16 = 171;
const OP_UGREATER_THAN: u16 = 172;
const OP_SGREATER_THAN: u16 = 173;
const OP_UGREATER_THAN_EQUAL: u16 = 174;
const OP_SGREATER_THAN_EQUAL: u16 = 175;
const OP_ULESS_THAN: u16 = 176;
const OP_SLESS_THAN: u16 = 177;
const OP_ULESS_THAN_EQUAL: u16 = 178;
const OP_SLESS_THAN_EQUAL: u16 = 179;
const OP_FORD_EQUAL: u16 = 180;
const OP_FORD_NOT_EQUAL: u16 = 182;
const OP_FORD_LESS_THAN: u16 = 184;
const OP_FORD_GREATER_THAN: u16 = 186;
const OP_FORD_LESS_THAN_EQUAL: u16 = 188;
const OP_FORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_IADD: u16 = 234;
const OP_ATOMIC_SMIN: u16 = 237;
const OP_ATOMIC_UMIN: u16 = 238;
const OP_ATOMIC_SMAX: u16 = 239;
const OP_ATOMIC_UMAX: u16 = 240;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;

// GLSL.std.450 extended instruction IDs
const GLSL_FABS: u32 = 4;
const GLSL_SABS: u32 = 5;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_FMAX: u32 = 40;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FMA: u32 = 50;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_U_MSB: u32 = 75;

// Atomic scopes & semantics
const SCOPE_DEVICE: u32 = 1;
const SEMANTICS_NONE: u32 = 0;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_INT8: u32 = 39;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_STORAGE_BUFFER_8BIT_ACCESS: u32 = 4448;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;

// Addressing / Memory models / Execution model / Execution mode
const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64: u32 = 5348;
const MEM_MODEL_GLSL450: u32 = 1;
const EXEC_MODEL_GLCOMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Storage Classes
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

// Decorations & BuiltIns
const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_OFFSET: u32 = 35;
const BUILTIN_NUM_WORKGROUPS: u32 = 24;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

// Memory operands & Barrier scopes/semantics
const MEM_OPERAND_ALIGNED: u32 = 0x2;
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const SEMANTICS_ACQ_REL_SUBGROUP: u32 = 0x8 | 0x40 | 0x80 | 0x100;
const SEMANTICS_ACQ_REL_WORKGROUP: u32 = 0x8 | 0x100;
const SEMANTICS_ACQ_REL_UNIFORM_WORKGROUP: u32 = 0x8 | 0x40 | 0x100;

const WARP32_OPCODES: &[&str] = &["match", "redux"];

/// Push-constant layout entry for a single CUDA kernel parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvParamField {
    pub name: String,
    pub ty: PtxType,
    pub offset: u32,
    pub size: u32,
}

/// Compiled SPIR-V 1.5 compute shader module + PushConstant ABI layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledSpirvKernel {
    pub name: String,
    pub block_dim: [u32; 3],
    pub push_constant_size: u32,
    pub params: Vec<SpirvParamField>,
    pub shared_memory_bytes: u32,
    pub words: Vec<u32>,
}

fn push_inst(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = (operands.len() + 1) as u32;
    buf.push((word_count << 16) | (opcode as u32));
    buf.extend_from_slice(operands);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValClass {
    Bool,
    U32,
    U64,
    F32,
    F64,
}

impl ValClass {
    fn from_ptx(ty: PtxType) -> PtxResult<Self> {
        match ty {
            PtxType::Pred => Ok(Self::Bool),
            PtxType::U8
            | PtxType::S8
            | PtxType::B8
            | PtxType::U16
            | PtxType::S16
            | PtxType::B16
            | PtxType::F16
            | PtxType::U32
            | PtxType::S32
            | PtxType::B32 => Ok(Self::U32),
            PtxType::U64 | PtxType::S64 | PtxType::B64 => Ok(Self::U64),
            PtxType::F32 => Ok(Self::F32),
            PtxType::F64 => Ok(Self::F64),
        }
    }

    fn byte_size(self) -> u32 {
        match self {
            Self::Bool | Self::U32 | Self::F32 => 4,
            Self::U64 | Self::F64 => 8,
        }
    }
}

#[derive(Clone, Copy)]
struct LoopContext {
    header_label: u32,
    continue_label: u32,
    exit_label: u32,
    break_target_idx: usize,
}

struct SpirvBuilder {
    next_id: u32,
    uses_f64: bool,
    uses_16bit: bool,
    uses_8bit: bool,
    uses_subgroup: bool,
    uses_subgroup_ballot: bool,
    uses_subgroup_shuffle: bool,
    glsl_ext_id: u32,

    // Fixed type IDs
    ty_void: u32,
    ty_fn: u32,
    ty_bool: u32,
    ty_u8: Option<u32>,
    ty_u16: Option<u32>,
    ty_u32: u32,
    ty_u64: u32,
    ty_f32: u32,
    ty_f64: Option<u32>,
    ty_v2f32: u32,
    ty_v3u32: u32,
    ty_v4u32: Option<u32>,

    // Pointer types
    ptr_in_v3u32: u32,
    ptr_in_u32: u32,
    ptr_fn_bool: u32,
    ptr_fn_u32: u32,
    ptr_fn_u64: u32,
    ptr_fn_f32: u32,
    ptr_fn_f64: Option<u32>,

    // PhysicalStorageBuffer block struct + pointer types
    psb_u8_blk: Option<(u32, u32, u32)>,
    psb_u16_blk: Option<(u32, u32, u32)>,
    psb_u32_blk: u32,
    ptr_psb_u32_blk: u32,
    ptr_psb_u32: u32,
    psb_f32_blk: u32,
    ptr_psb_f32_blk: u32,
    ptr_psb_f32: u32,
    psb_u64_blk: u32,
    ptr_psb_u64_blk: u32,
    ptr_psb_u64: u32,
    psb_f64_blk: Option<(u32, u32, u32)>,

    // PushConstant struct & pointer types
    pc_struct: Option<u32>,
    ptr_pc_struct: Option<u32>,
    var_pc: Option<u32>,
    ptr_pc_u32: Option<u32>,
    ptr_pc_u64: Option<u32>,
    ptr_pc_f32: Option<u32>,
    ptr_pc_f64: Option<u32>,

    // Built-in global Input variables
    var_lid: u32,
    var_wgid: u32,
    var_nwg: u32,
    var_subgroup_lid: Option<u32>,

    // Shared memory (Workgroup array of u32)
    var_lds: Option<u32>,
    ptr_wg_u32: Option<u32>,
    shared_byte_offsets: BTreeMap<String, u32>,
    total_shared_bytes: u32,

    // Local memory (Function-scope array of u32)
    var_local: Option<u32>,
    local_byte_offsets: BTreeMap<String, u32>,
    total_local_bytes: u32,

    // Sections emitted in strict SPIR-V order
    decorations: Vec<u32>,
    types_and_globals: Vec<u32>,
    constants: Vec<u32>,
    fn_vars: Vec<u32>,
    fn_body: Vec<u32>,

    // Constant caches
    const_bool_true: Option<u32>,
    const_bool_false: Option<u32>,
    const_u32_map: HashMap<u32, u32>,
    const_u64_map: HashMap<u64, u32>,
    const_f32_map: HashMap<u32, u32>,
    const_f64_map: HashMap<u64, u32>,

    // Kernel symbol tables
    block_dim: [u32; 3],
    param_info: BTreeMap<String, (u32, PtxType)>,
    reg_vars: BTreeMap<String, (u32, PtxType)>,
    label_indices: BTreeMap<String, usize>,
    terminated: bool,
}

impl SpirvBuilder {
    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn new(
        kernel: &KernelEntry,
        block_dim: [u32; 3],
    ) -> PtxResult<(Self, Vec<SpirvParamField>, u32)> {
        if block_dim[0] == 0
            || block_dim[1] == 0
            || block_dim[2] == 0
            || block_dim[0]
                .saturating_mul(block_dim[1])
                .saturating_mul(block_dim[2])
                > 1024
        {
            return Err(PtxError::SemanticError {
                msg: format!("invalid SPIR-V block_dim {block_dim:?}"),
            });
        }

        let uses_f64 = kernel.params.iter().any(|p| p.ty == PtxType::F64)
            || kernel.body.iter().any(|s| match s {
                Statement::RegDecl(r) => r.ty == PtxType::F64,
                Statement::SharedDecl(sd) => sd.ty == PtxType::F64,
                Statement::LocalDecl(ld) => ld.ty == PtxType::F64,
                Statement::Inst(inst) => inst.modifiers.iter().any(|m| m == ".f64"),
                Statement::Label(_) | Statement::Call(_) => false,
            });
        let is_16 =
            |t: PtxType| matches!(t, PtxType::U16 | PtxType::S16 | PtxType::B16 | PtxType::F16);
        let uses_16bit = kernel.params.iter().any(|p| is_16(p.ty))
            || kernel.body.iter().any(|s| match s {
                Statement::RegDecl(r) => is_16(r.ty),
                Statement::SharedDecl(sd) => is_16(sd.ty),
                Statement::LocalDecl(ld) => is_16(ld.ty),
                Statement::Inst(inst) => inst
                    .modifiers
                    .iter()
                    .any(|m| matches!(m.as_str(), ".u16" | ".s16" | ".b16" | ".f16")),
                Statement::Label(_) | Statement::Call(_) => false,
            });
        let is_8 = |t: PtxType| matches!(t, PtxType::U8 | PtxType::S8 | PtxType::B8);
        let uses_8bit = kernel.params.iter().any(|p| is_8(p.ty))
            || kernel.body.iter().any(|s| match s {
                Statement::RegDecl(r) => is_8(r.ty),
                Statement::SharedDecl(sd) => is_8(sd.ty),
                Statement::LocalDecl(ld) => is_8(ld.ty),
                Statement::Inst(inst) => inst
                    .modifiers
                    .iter()
                    .any(|m| matches!(m.as_str(), ".u8" | ".s8" | ".b8")),
                Statement::Label(_) | Statement::Call(_) => false,
            });

        let mut b = Self {
            next_id: 1,
            uses_f64,
            uses_16bit,
            uses_8bit,
            uses_subgroup: false,
            uses_subgroup_ballot: false,
            uses_subgroup_shuffle: false,
            glsl_ext_id: 0,
            ty_void: 0,
            ty_fn: 0,
            ty_bool: 0,
            ty_u8: None,
            ty_u16: None,
            ty_u32: 0,
            ty_u64: 0,
            ty_f32: 0,
            ty_f64: None,
            ty_v2f32: 0,
            ty_v3u32: 0,
            ty_v4u32: None,
            ptr_in_v3u32: 0,
            ptr_in_u32: 0,
            ptr_fn_bool: 0,
            ptr_fn_u32: 0,
            ptr_fn_u64: 0,
            ptr_fn_f32: 0,
            ptr_fn_f64: None,
            psb_u8_blk: None,
            psb_u16_blk: None,
            psb_u32_blk: 0,
            ptr_psb_u32_blk: 0,
            ptr_psb_u32: 0,
            psb_f32_blk: 0,
            ptr_psb_f32_blk: 0,
            ptr_psb_f32: 0,
            psb_u64_blk: 0,
            ptr_psb_u64_blk: 0,
            ptr_psb_u64: 0,
            psb_f64_blk: None,
            pc_struct: None,
            ptr_pc_struct: None,
            var_pc: None,
            ptr_pc_u32: None,
            ptr_pc_u64: None,
            ptr_pc_f32: None,
            ptr_pc_f64: None,
            var_lid: 0,
            var_wgid: 0,
            var_nwg: 0,
            var_subgroup_lid: None,
            var_lds: None,
            ptr_wg_u32: None,
            shared_byte_offsets: BTreeMap::new(),
            total_shared_bytes: 0,
            var_local: None,
            local_byte_offsets: BTreeMap::new(),
            total_local_bytes: 0,
            decorations: Vec::new(),
            types_and_globals: Vec::new(),
            constants: Vec::new(),
            fn_vars: Vec::new(),
            fn_body: Vec::new(),
            const_bool_true: None,
            const_bool_false: None,
            const_u32_map: HashMap::new(),
            const_u64_map: HashMap::new(),
            const_f32_map: HashMap::new(),
            const_f64_map: HashMap::new(),
            block_dim,
            param_info: BTreeMap::new(),
            reg_vars: BTreeMap::new(),
            label_indices: BTreeMap::new(),
            terminated: false,
        };

        // 1. Core scalar & vector types
        b.glsl_ext_id = b.alloc_id();
        b.ty_void = b.alloc_id();
        push_inst(&mut b.types_and_globals, OP_TYPE_VOID, &[b.ty_void]);
        b.ty_fn = b.alloc_id();
        push_inst(
            &mut b.types_and_globals,
            OP_TYPE_FUNCTION,
            &[b.ty_fn, b.ty_void],
        );
        b.ty_bool = b.alloc_id();
        push_inst(&mut b.types_and_globals, OP_TYPE_BOOL, &[b.ty_bool]);
        if uses_8bit {
            let u8_id = b.alloc_id();
            push_inst(&mut b.types_and_globals, OP_TYPE_INT, &[u8_id, 8, 0]);
            b.ty_u8 = Some(u8_id);
        }
        if uses_16bit {
            let u16_id = b.alloc_id();
            push_inst(&mut b.types_and_globals, OP_TYPE_INT, &[u16_id, 16, 0]);
            b.ty_u16 = Some(u16_id);
        }
        b.ty_u32 = b.alloc_id();
        push_inst(&mut b.types_and_globals, OP_TYPE_INT, &[b.ty_u32, 32, 0]);
        b.ty_u64 = b.alloc_id();
        push_inst(&mut b.types_and_globals, OP_TYPE_INT, &[b.ty_u64, 64, 0]);
        b.ty_f32 = b.alloc_id();
        push_inst(&mut b.types_and_globals, OP_TYPE_FLOAT, &[b.ty_f32, 32]);
        if uses_f64 {
            let f64_id = b.alloc_id();
            push_inst(&mut b.types_and_globals, OP_TYPE_FLOAT, &[f64_id, 64]);
            b.ty_f64 = Some(f64_id);
        }
        b.ty_v2f32 = b.alloc_id();
        push_inst(
            &mut b.types_and_globals,
            OP_TYPE_VECTOR,
            &[b.ty_v2f32, b.ty_f32, 2],
        );
        b.ty_v3u32 = b.alloc_id();
        push_inst(
            &mut b.types_and_globals,
            OP_TYPE_VECTOR,
            &[b.ty_v3u32, b.ty_u32, 3],
        );

        // 2. Input built-in pointer types & globals
        b.ptr_in_v3u32 = b.alloc_id();
        push_inst(
            &mut b.types_and_globals,
            OP_TYPE_POINTER,
            &[b.ptr_in_v3u32, SC_INPUT, b.ty_v3u32],
        );
        b.ptr_in_u32 = b.alloc_id();
        push_inst(
            &mut b.types_and_globals,
            OP_TYPE_POINTER,
            &[b.ptr_in_u32, SC_INPUT, b.ty_u32],
        );

        b.var_lid = b.alloc_id();
        push_inst(
            &mut b.decorations,
            OP_DECORATE,
            &[b.var_lid, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID],
        );
        push_inst(
            &mut b.types_and_globals,
            OP_VARIABLE,
            &[b.ptr_in_v3u32, b.var_lid, SC_INPUT],
        );

        b.var_wgid = b.alloc_id();
        push_inst(
            &mut b.decorations,
            OP_DECORATE,
            &[b.var_wgid, DEC_BUILTIN, BUILTIN_WORKGROUP_ID],
        );
        push_inst(
            &mut b.types_and_globals,
            OP_VARIABLE,
            &[b.ptr_in_v3u32, b.var_wgid, SC_INPUT],
        );

        b.var_nwg = b.alloc_id();
        push_inst(
            &mut b.decorations,
            OP_DECORATE,
            &[b.var_nwg, DEC_BUILTIN, BUILTIN_NUM_WORKGROUPS],
        );
        push_inst(
            &mut b.types_and_globals,
            OP_VARIABLE,
            &[b.ptr_in_v3u32, b.var_nwg, SC_INPUT],
        );

        // 3. Function-scope pointer types for PTX virtual registers
        b.ptr_fn_bool = b.alloc_id();
        push_inst(
            &mut b.types_and_globals,
            OP_TYPE_POINTER,
            &[b.ptr_fn_bool, SC_FUNCTION, b.ty_bool],
        );
        b.ptr_fn_u32 = b.alloc_id();
        push_inst(
            &mut b.types_and_globals,
            OP_TYPE_POINTER,
            &[b.ptr_fn_u32, SC_FUNCTION, b.ty_u32],
        );
        b.ptr_fn_u64 = b.alloc_id();
        push_inst(
            &mut b.types_and_globals,
            OP_TYPE_POINTER,
            &[b.ptr_fn_u64, SC_FUNCTION, b.ty_u64],
        );
        b.ptr_fn_f32 = b.alloc_id();
        push_inst(
            &mut b.types_and_globals,
            OP_TYPE_POINTER,
            &[b.ptr_fn_f32, SC_FUNCTION, b.ty_f32],
        );
        if let Some(f64_id) = b.ty_f64 {
            let p = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_TYPE_POINTER,
                &[p, SC_FUNCTION, f64_id],
            );
            b.ptr_fn_f64 = Some(p);
        }

        // 4. PhysicalStorageBuffer Block-decorated scalar structs (Vulkan VUID-04708)
        if let Some(u8_id) = b.ty_u8 {
            b.psb_u8_blk = Some(b.define_psb_scalar(u8_id));
        }
        if let Some(u16_id) = b.ty_u16 {
            b.psb_u16_blk = Some(b.define_psb_scalar(u16_id));
        }
        let (blk, pblk, pelem) = b.define_psb_scalar(b.ty_u32);
        b.psb_u32_blk = blk;
        b.ptr_psb_u32_blk = pblk;
        b.ptr_psb_u32 = pelem;

        let (blk, pblk, pelem) = b.define_psb_scalar(b.ty_f32);
        b.psb_f32_blk = blk;
        b.ptr_psb_f32_blk = pblk;
        b.ptr_psb_f32 = pelem;

        let (blk, pblk, pelem) = b.define_psb_scalar(b.ty_u64);
        b.psb_u64_blk = blk;
        b.ptr_psb_u64_blk = pblk;
        b.ptr_psb_u64 = pelem;

        if let Some(f64_id) = b.ty_f64 {
            b.psb_f64_blk = Some(b.define_psb_scalar(f64_id));
        }

        // 5. PushConstant parameter block
        let mut param_fields = Vec::with_capacity(kernel.params.len());
        let mut pc_member_types = Vec::with_capacity(kernel.params.len());
        let mut cursor = 0u32;
        for (idx, p) in kernel.params.iter().enumerate() {
            let vc = ValClass::from_ptx(p.ty)?;
            let sz = vc.byte_size();
            cursor = (cursor + sz - 1) & !(sz - 1);
            param_fields.push(SpirvParamField {
                name: p.name.clone(),
                ty: p.ty,
                offset: cursor,
                size: sz,
            });
            b.param_info.insert(p.name.clone(), (idx as u32, p.ty));
            pc_member_types.push(b.spirv_type(vc));
            cursor += sz;
        }
        let pc_size = (cursor + 3) & !3;
        if pc_size > 128 {
            return Err(PtxError::SemanticError {
                msg: format!(
                    "kernel `{}` parameter block ({pc_size} bytes) exceeds 128-byte Vulkan PushConstant guarantee",
                    kernel.name
                ),
            });
        }
        if !pc_member_types.is_empty() {
            let st = b.alloc_id();
            let mut ops = Vec::with_capacity(1 + pc_member_types.len());
            ops.push(st);
            ops.extend_from_slice(&pc_member_types);
            push_inst(&mut b.types_and_globals, OP_TYPE_STRUCT, &ops);
            push_inst(&mut b.decorations, OP_DECORATE, &[st, DEC_BLOCK]);
            for (idx, pf) in param_fields.iter().enumerate() {
                push_inst(
                    &mut b.decorations,
                    OP_MEMBER_DECORATE,
                    &[st, idx as u32, DEC_OFFSET, pf.offset],
                );
            }
            let ptr_st = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_TYPE_POINTER,
                &[ptr_st, SC_PUSH_CONSTANT, st],
            );
            let var_pc = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_VARIABLE,
                &[ptr_st, var_pc, SC_PUSH_CONSTANT],
            );
            b.pc_struct = Some(st);
            b.ptr_pc_struct = Some(ptr_st);
            b.var_pc = Some(var_pc);

            let pu32 = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_TYPE_POINTER,
                &[pu32, SC_PUSH_CONSTANT, b.ty_u32],
            );
            b.ptr_pc_u32 = Some(pu32);
            let pu64 = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_TYPE_POINTER,
                &[pu64, SC_PUSH_CONSTANT, b.ty_u64],
            );
            b.ptr_pc_u64 = Some(pu64);
            let pf32 = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_TYPE_POINTER,
                &[pf32, SC_PUSH_CONSTANT, b.ty_f32],
            );
            b.ptr_pc_f32 = Some(pf32);
            if let Some(f64_id) = b.ty_f64 {
                let pf64 = b.alloc_id();
                push_inst(
                    &mut b.types_and_globals,
                    OP_TYPE_POINTER,
                    &[pf64, SC_PUSH_CONSTANT, f64_id],
                );
                b.ptr_pc_f64 = Some(pf64);
            }
        }

        // 6. Collect .shared declarations -> single Workgroup u32[] array
        let mut shared_cursor = 0u32;
        for stmt in &kernel.body {
            if let Statement::SharedDecl(sd) = stmt {
                let align = sd.align.max(4);
                shared_cursor = (shared_cursor + align - 1) & !(align - 1);
                b.shared_byte_offsets.insert(sd.name.clone(), shared_cursor);
                shared_cursor = shared_cursor.saturating_add(sd.total_bytes());
            }
        }
        b.total_shared_bytes = shared_cursor;
        if b.total_shared_bytes > 65_536 {
            return Err(PtxError::SemanticError {
                msg: format!(
                    "shared memory ({} bytes) exceeds 64 KiB Polaris LDS limit",
                    b.total_shared_bytes
                ),
            });
        }
        if b.total_shared_bytes > 0 {
            let lds_dwords = b.total_shared_bytes.div_ceil(4);
            let len_id = b.alloc_id();
            let ty_arr = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_CONSTANT,
                &[b.ty_u32, len_id, lds_dwords],
            );
            push_inst(
                &mut b.types_and_globals,
                OP_TYPE_ARRAY,
                &[ty_arr, b.ty_u32, len_id],
            );
            let ptr_arr = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_TYPE_POINTER,
                &[ptr_arr, SC_WORKGROUP, ty_arr],
            );
            let ptr_elem = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_TYPE_POINTER,
                &[ptr_elem, SC_WORKGROUP, b.ty_u32],
            );
            let var_lds = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_VARIABLE,
                &[ptr_arr, var_lds, SC_WORKGROUP],
            );
            b.var_lds = Some(var_lds);
            b.ptr_wg_u32 = Some(ptr_elem);
        }

        // 6b. Collect .local declarations -> single Function-scope u32[] array
        let mut local_cursor = 0u32;
        for stmt in &kernel.body {
            if let Statement::LocalDecl(ld) = stmt {
                let align = ld.align.max(4);
                local_cursor = (local_cursor + align - 1) & !(align - 1);
                b.local_byte_offsets.insert(ld.name.clone(), local_cursor);
                local_cursor = local_cursor.saturating_add(ld.total_bytes());
            }
        }
        b.total_local_bytes = local_cursor;
        if b.total_local_bytes > 0 {
            let loc_dwords = b.total_local_bytes.div_ceil(4);
            let len_id = b.alloc_id();
            let ty_arr = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_CONSTANT,
                &[b.ty_u32, len_id, loc_dwords],
            );
            push_inst(
                &mut b.types_and_globals,
                OP_TYPE_ARRAY,
                &[ty_arr, b.ty_u32, len_id],
            );
            let ptr_arr = b.alloc_id();
            push_inst(
                &mut b.types_and_globals,
                OP_TYPE_POINTER,
                &[ptr_arr, SC_FUNCTION, ty_arr],
            );
            let var_local = b.alloc_id();
            push_inst(
                &mut b.fn_vars,
                OP_VARIABLE,
                &[ptr_arr, var_local, SC_FUNCTION],
            );
            b.var_local = Some(var_local);
        }

        // 7. Collect register declarations (Function-scope OpVariables) and label indices
        for (idx, stmt) in kernel.body.iter().enumerate() {
            match stmt {
                Statement::RegDecl(decl) => {
                    let vc = ValClass::from_ptx(decl.ty)?;
                    let ptr_ty = b.fn_ptr_type(vc);
                    match decl.count {
                        Some(n) => {
                            for r in 0..n {
                                let name = format!("{}{r}", decl.prefix);
                                let vid = b.alloc_id();
                                push_inst(&mut b.fn_vars, OP_VARIABLE, &[ptr_ty, vid, SC_FUNCTION]);
                                b.reg_vars.insert(name, (vid, decl.ty));
                            }
                        }
                        None => {
                            let vid = b.alloc_id();
                            push_inst(&mut b.fn_vars, OP_VARIABLE, &[ptr_ty, vid, SC_FUNCTION]);
                            b.reg_vars.insert(decl.prefix.clone(), (vid, decl.ty));
                        }
                    }
                }
                Statement::Label(lbl) => {
                    b.label_indices.insert(lbl.clone(), idx);
                }
                _ => {}
            }
        }

        Ok((b, param_fields, pc_size))
    }

    fn define_psb_scalar(&mut self, elem_ty: u32) -> (u32, u32, u32) {
        let blk = self.alloc_id();
        push_inst(&mut self.types_and_globals, OP_TYPE_STRUCT, &[blk, elem_ty]);
        push_inst(&mut self.decorations, OP_DECORATE, &[blk, DEC_BLOCK]);
        push_inst(
            &mut self.decorations,
            OP_MEMBER_DECORATE,
            &[blk, 0, DEC_OFFSET, 0],
        );
        let ptr_blk = self.alloc_id();
        push_inst(
            &mut self.types_and_globals,
            OP_TYPE_POINTER,
            &[ptr_blk, SC_PHYSICAL_STORAGE_BUFFER, blk],
        );
        let ptr_elem = self.alloc_id();
        push_inst(
            &mut self.types_and_globals,
            OP_TYPE_POINTER,
            &[ptr_elem, SC_PHYSICAL_STORAGE_BUFFER, elem_ty],
        );
        (blk, ptr_blk, ptr_elem)
    }

    fn spirv_type(&self, vc: ValClass) -> u32 {
        match vc {
            ValClass::Bool => self.ty_bool,
            ValClass::U32 => self.ty_u32,
            ValClass::U64 => self.ty_u64,
            ValClass::F32 => self.ty_f32,
            ValClass::F64 => self.ty_f64.unwrap_or(self.ty_u64),
        }
    }

    fn fn_ptr_type(&self, vc: ValClass) -> u32 {
        match vc {
            ValClass::Bool => self.ptr_fn_bool,
            ValClass::U32 => self.ptr_fn_u32,
            ValClass::U64 => self.ptr_fn_u64,
            ValClass::F32 => self.ptr_fn_f32,
            ValClass::F64 => self.ptr_fn_f64.unwrap_or(self.ptr_fn_u64),
        }
    }

    fn const_bool(&mut self, val: bool) -> u32 {
        if val {
            if let Some(id) = self.const_bool_true {
                return id;
            }
            let id = self.alloc_id();
            push_inst(&mut self.constants, OP_CONSTANT_TRUE, &[self.ty_bool, id]);
            self.const_bool_true = Some(id);
            id
        } else {
            if let Some(id) = self.const_bool_false {
                return id;
            }
            let id = self.alloc_id();
            push_inst(&mut self.constants, OP_CONSTANT_FALSE, &[self.ty_bool, id]);
            self.const_bool_false = Some(id);
            id
        }
    }

    fn ensure_subgroup_init(&mut self) -> (u32, u32) {
        self.uses_subgroup = true;
        let var_sgid = match self.var_subgroup_lid {
            Some(id) => id,
            None => {
                let id = self.alloc_id();
                push_inst(
                    &mut self.decorations,
                    OP_DECORATE,
                    &[id, DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID],
                );
                push_inst(
                    &mut self.types_and_globals,
                    OP_VARIABLE,
                    &[self.ptr_in_u32, id, SC_INPUT],
                );
                self.var_subgroup_lid = Some(id);
                id
            }
        };
        let ty_v4u32 = match self.ty_v4u32 {
            Some(id) => id,
            None => {
                let id = self.alloc_id();
                push_inst(
                    &mut self.types_and_globals,
                    OP_TYPE_VECTOR,
                    &[id, self.ty_u32, 4],
                );
                self.ty_v4u32 = Some(id);
                id
            }
        };
        (var_sgid, ty_v4u32)
    }

    /// Loads hardware `SubgroupLocalInvocationId` (0..63 on RADV Polaris10 Wave64).
    fn emit_hw_lane(&mut self) -> u32 {
        let (var_sgid, _) = self.ensure_subgroup_init();
        let hw = self.alloc_id();
        push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, hw, var_sgid]);
        hw
    }

    /// Returns `(lane32, half_base, is_upper)` partitioning Wave64 into two 32-lane sub-warps.
    fn emit_warp32_lane_partition(&mut self) -> (u32, u32, u32) {
        let hw = self.emit_hw_lane();
        let c31 = self.const_u32(31);
        let c32 = self.const_u32(32);
        let lane32 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u32, lane32, hw, c31],
        );
        let half_base = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u32, half_base, hw, c32],
        );
        let is_upper = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_UGREATER_THAN_EQUAL,
            &[self.ty_bool, is_upper, hw, c32],
        );
        (lane32, half_base, is_upper)
    }

    fn emit_warp32_ballot(&mut self, pred_id: u32) -> u32 {
        let (_, ty_v4u32) = self.ensure_subgroup_init();
        self.uses_subgroup_ballot = true;
        let (_, _, is_upper) = self.emit_warp32_lane_partition();
        let scope_sg = self.const_u32(SCOPE_SUBGROUP);
        let vec4 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_GROUP_NON_UNIFORM_BALLOT,
            &[ty_v4u32, vec4, scope_sg, pred_id],
        );
        let lo = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, lo, vec4, 0],
        );
        let hi = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, hi, vec4, 1],
        );
        let res = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SELECT,
            &[self.ty_u32, res, is_upper, hi, lo],
        );
        res
    }

    fn emit_clz32(&mut self, val32: u32) -> u32 {
        let msb = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_EXT_INST,
            &[self.ty_u32, msb, self.glsl_ext_id, GLSL_FIND_U_MSB, val32],
        );
        let c31 = self.const_u32(31);
        let c32 = self.const_u32(32);
        let c0 = self.const_u32(0);
        let diff = self.alloc_id();
        push_inst(&mut self.fn_body, OP_ISUB, &[self.ty_u32, diff, c31, msb]);
        let is_zero = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_IEQUAL,
            &[self.ty_bool, is_zero, val32, c0],
        );
        let res = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SELECT,
            &[self.ty_u32, res, is_zero, c32, diff],
        );
        res
    }

    fn split_u64_to_u32(&mut self, val64: u32) -> (u32, u32) {
        let lo = self.alloc_id();
        push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u32, lo, val64]);
        let c32_64 = self.const_u64(32);
        let hi64 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u64, hi64, val64, c32_64],
        );
        let hi = self.alloc_id();
        push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u32, hi, hi64]);
        (lo, hi)
    }

    fn extract_byte_i32(&mut self, val_id: u32, byte_idx: u32, signed: bool) -> u32 {
        if signed {
            let lshift = 24 - byte_idx * 8;
            let pre = if lshift > 0 {
                let c_shl = self.const_u32(lshift);
                let s = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.ty_u32, s, val_id, c_shl],
                );
                s
            } else {
                val_id
            };
            let c24 = self.const_u32(24);
            let res = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_SHIFT_RIGHT_ARITHMETIC,
                &[self.ty_u32, res, pre, c24],
            );
            res
        } else {
            let shifted = if byte_idx > 0 {
                let c_shr = self.const_u32(byte_idx * 8);
                let s = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.ty_u32, s, val_id, c_shr],
                );
                s
            } else {
                val_id
            };
            if byte_idx < 3 {
                let mask = self.const_u32(0xFF);
                let res = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, res, shifted, mask],
                );
                res
            } else {
                shifted
            }
        }
    }

    fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.const_u32_map.get(&val) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.constants, OP_CONSTANT, &[self.ty_u32, id, val]);
        self.const_u32_map.insert(val, id);
        id
    }

    fn const_u64(&mut self, val: u64) -> u32 {
        if let Some(&id) = self.const_u64_map.get(&val) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.constants,
            OP_CONSTANT,
            &[self.ty_u64, id, val as u32, (val >> 32) as u32],
        );
        self.const_u64_map.insert(val, id);
        id
    }

    fn const_f32(&mut self, val: f32) -> u32 {
        let bits = val.to_bits();
        if let Some(&id) = self.const_f32_map.get(&bits) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.constants, OP_CONSTANT, &[self.ty_f32, id, bits]);
        self.const_f32_map.insert(bits, id);
        id
    }

    fn const_f64(&mut self, val: f64) -> u32 {
        let bits = val.to_bits();
        if let Some(&id) = self.const_f64_map.get(&bits) {
            return id;
        }
        let id = self.alloc_id();
        let ty = self.ty_f64.unwrap_or(self.ty_u64);
        push_inst(
            &mut self.constants,
            OP_CONSTANT,
            &[ty, id, bits as u32, (bits >> 32) as u32],
        );
        self.const_f64_map.insert(bits, id);
        id
    }

    fn convert_value(
        &mut self,
        val_id: u32,
        from: ValClass,
        to: ValClass,
        line: usize,
    ) -> PtxResult<u32> {
        if from == to {
            return Ok(val_id);
        }
        if from.byte_size() == to.byte_size() && from != ValClass::Bool && to != ValClass::Bool {
            let res = self.alloc_id();
            let dst_ty = self.spirv_type(to);
            push_inst(&mut self.fn_body, OP_BITCAST, &[dst_ty, res, val_id]);
            return Ok(res);
        }
        Err(PtxError::SemanticError {
            msg: format!("incompatible SPIR-V value conversion {from:?} -> {to:?} at line {line}"),
        })
    }

    fn load_reg(&mut self, reg: &str, expected: ValClass, line: usize) -> PtxResult<u32> {
        let &(var_id, rty) = self
            .reg_vars
            .get(reg)
            .ok_or_else(|| PtxError::SemanticError {
                msg: format!("use of undeclared PTX register `{reg}` at line {line}"),
            })?;
        let rvc = ValClass::from_ptx(rty)?;
        let raw = self.alloc_id();
        let spv_ty = self.spirv_type(rvc);
        push_inst(&mut self.fn_body, OP_LOAD, &[spv_ty, raw, var_id]);
        self.convert_value(raw, rvc, expected, line)
    }

    fn store_reg(
        &mut self,
        reg: &str,
        val_id: u32,
        val_vc: ValClass,
        line: usize,
    ) -> PtxResult<()> {
        let &(var_id, rty) = self
            .reg_vars
            .get(reg)
            .ok_or_else(|| PtxError::SemanticError {
                msg: format!("use of undeclared PTX register `{reg}` at line {line}"),
            })?;
        let rvc = ValClass::from_ptx(rty)?;
        let conv = self.convert_value(val_id, val_vc, rvc, line)?;
        push_inst(&mut self.fn_body, OP_STORE, &[var_id, conv]);
        Ok(())
    }

    fn load_special_reg(&mut self, sr: &str, line: usize) -> PtxResult<u32> {
        let (var, comp) = match sr {
            "%tid.x" => (Some(self.var_lid), 0),
            "%tid.y" => (Some(self.var_lid), 1),
            "%tid.z" => (Some(self.var_lid), 2),
            "%ctaid.x" => (Some(self.var_wgid), 0),
            "%ctaid.y" => (Some(self.var_wgid), 1),
            "%ctaid.z" => (Some(self.var_wgid), 2),
            "%nctaid.x" => (Some(self.var_nwg), 0),
            "%nctaid.y" => (Some(self.var_nwg), 1),
            "%nctaid.z" => (Some(self.var_nwg), 2),
            "%ntid.x" => return Ok(self.const_u32(self.block_dim[0])),
            "%ntid.y" => return Ok(self.const_u32(self.block_dim[1])),
            "%ntid.z" => return Ok(self.const_u32(self.block_dim[2])),
            "%laneid" => return Ok(self.emit_warp32_lane_partition().0),
            "%lanemask_eq" => {
                let (lane32, _, _) = self.emit_warp32_lane_partition();
                let one = self.const_u32(1);
                let eq = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.ty_u32, eq, one, lane32],
                );
                return Ok(eq);
            }
            "%lanemask_lt" => {
                let (lane32, _, _) = self.emit_warp32_lane_partition();
                let one = self.const_u32(1);
                let eq = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.ty_u32, eq, one, lane32],
                );
                let lt = self.alloc_id();
                push_inst(&mut self.fn_body, OP_ISUB, &[self.ty_u32, lt, eq, one]);
                return Ok(lt);
            }
            "%lanemask_le" => {
                let (lane32, _, _) = self.emit_warp32_lane_partition();
                let one = self.const_u32(1);
                let eq = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.ty_u32, eq, one, lane32],
                );
                let lt = self.alloc_id();
                push_inst(&mut self.fn_body, OP_ISUB, &[self.ty_u32, lt, eq, one]);
                let le = self.alloc_id();
                push_inst(&mut self.fn_body, OP_BITWISE_OR, &[self.ty_u32, le, eq, lt]);
                return Ok(le);
            }
            "%lanemask_gt" => {
                let (lane32, _, _) = self.emit_warp32_lane_partition();
                let one = self.const_u32(1);
                let eq = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.ty_u32, eq, one, lane32],
                );
                let lt = self.alloc_id();
                push_inst(&mut self.fn_body, OP_ISUB, &[self.ty_u32, lt, eq, one]);
                let le = self.alloc_id();
                push_inst(&mut self.fn_body, OP_BITWISE_OR, &[self.ty_u32, le, eq, lt]);
                let gt = self.alloc_id();
                push_inst(&mut self.fn_body, OP_NOT, &[self.ty_u32, gt, le]);
                return Ok(gt);
            }
            "%lanemask_ge" => {
                let (lane32, _, _) = self.emit_warp32_lane_partition();
                let one = self.const_u32(1);
                let eq = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.ty_u32, eq, one, lane32],
                );
                let lt = self.alloc_id();
                push_inst(&mut self.fn_body, OP_ISUB, &[self.ty_u32, lt, eq, one]);
                let ge = self.alloc_id();
                push_inst(&mut self.fn_body, OP_NOT, &[self.ty_u32, ge, lt]);
                return Ok(ge);
            }
            "%warpid" => {
                return Err(PtxError::UnsupportedWarpOperation {
                    line,
                    opcode: sr.to_string(),
                });
            }
            other => {
                return Err(PtxError::UnsupportedInstruction {
                    line,
                    opcode: other.to_string(),
                });
            }
        };
        let v = var.ok_or_else(|| PtxError::SemanticError {
            msg: format!("internal special reg error for `{sr}`"),
        })?;
        let idx = self.const_u32(comp);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_ACCESS_CHAIN,
            &[self.ptr_in_u32, ptr, v, idx],
        );
        let val = self.alloc_id();
        push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, val, ptr]);
        Ok(val)
    }

    fn load_operand(&mut self, op: &Operand, expected: ValClass, line: usize) -> PtxResult<u32> {
        match op {
            Operand::Reg(r) => self.load_reg(r, expected, line),
            Operand::SpecialReg(sr) => {
                let v = self.load_special_reg(sr, line)?;
                self.convert_value(v, ValClass::U32, expected, line)
            }
            Operand::Symbol(sym) => {
                if let Some(&byte_off) = self.shared_byte_offsets.get(sym) {
                    match expected {
                        ValClass::U32 => Ok(self.const_u32(byte_off)),
                        ValClass::U64 => Ok(self.const_u64(byte_off as u64)),
                        _ => Err(PtxError::SemanticError {
                            msg: format!(
                                "invalid shared address target type {expected:?} at line {line}"
                            ),
                        }),
                    }
                } else if let Some(&byte_off) = self.local_byte_offsets.get(sym) {
                    match expected {
                        ValClass::U32 => Ok(self.const_u32(byte_off)),
                        ValClass::U64 => Ok(self.const_u64(byte_off as u64)),
                        _ => Err(PtxError::SemanticError {
                            msg: format!(
                                "invalid local address target type {expected:?} at line {line}"
                            ),
                        }),
                    }
                } else {
                    Err(PtxError::SemanticError {
                        msg: format!("unknown symbol `{sym}` at line {line}"),
                    })
                }
            }
            Operand::IntLit(v) => match expected {
                ValClass::U32 => Ok(self.const_u32(*v as u32)),
                ValClass::U64 => Ok(self.const_u64(*v as u64)),
                ValClass::F32 => Ok(self.const_f32(*v as f32)),
                ValClass::F64 => Ok(self.const_f64(*v as f64)),
                ValClass::Bool => Ok(self.const_bool(*v != 0)),
            },
            Operand::NegPred(inner) => {
                if expected != ValClass::Bool {
                    return Err(PtxError::SemanticError {
                        msg: format!(
                            "negated predicate operand requires Bool context, got {expected:?} at line {line}"
                        ),
                    });
                }
                let raw = self.load_operand(inner, ValClass::Bool, line)?;
                let res = self.alloc_id();
                push_inst(&mut self.fn_body, OP_LOGICAL_NOT, &[self.ty_bool, res, raw]);
                Ok(res)
            }
            Operand::FloatLit(v) => match expected {
                ValClass::F32 => Ok(self.const_f32(*v as f32)),
                ValClass::F64 => Ok(self.const_f64(*v)),
                _ => Err(PtxError::SemanticError {
                    msg: format!("cannot load float literal into {expected:?} at line {line}"),
                }),
            },
            other => Err(PtxError::SemanticError {
                msg: format!("unexpected value operand {other:?} at line {line}"),
            }),
        }
    }

    fn resolve_shared_word_ptr(&mut self, base: &str, offset: i64, line: usize) -> PtxResult<u32> {
        let Some(var_lds) = self.var_lds else {
            return Err(PtxError::SemanticError {
                msg: format!("shared memory access without .shared declaration at line {line}"),
            });
        };
        let ptr_wg_u32 = self.ptr_wg_u32.ok_or_else(|| PtxError::SemanticError {
            msg: "internal missing workgroup pointer type".to_string(),
        })?;

        let byte_off32 = if let Some(&sym_off) = self.shared_byte_offsets.get(base) {
            self.const_u32(sym_off)
        } else {
            let &(_, rty) = self
                .reg_vars
                .get(base)
                .ok_or_else(|| PtxError::SemanticError {
                    msg: format!("unknown shared address base `{base}` at line {line}"),
                })?;
            if rty.bit_width() == 32 {
                self.load_reg(base, ValClass::U32, line)?
            } else if rty.bit_width() == 64 {
                let raw64 = self.load_reg(base, ValClass::U64, line)?;
                let trunc = self.alloc_id();
                push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u32, trunc, raw64]);
                trunc
            } else {
                return Err(PtxError::SemanticError {
                    msg: format!("invalid shared address register `{base}` at line {line}"),
                });
            }
        };

        let eff_byte = if offset != 0 {
            let off_c = self.const_u32(offset as u32);
            let sum = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u32, sum, byte_off32, off_c],
            );
            sum
        } else {
            byte_off32
        };

        let c2 = self.const_u32(2);
        let word_idx = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u32, word_idx, eff_byte, c2],
        );
        let elem_ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_ACCESS_CHAIN,
            &[ptr_wg_u32, elem_ptr, var_lds, word_idx],
        );
        Ok(elem_ptr)
    }

    /// Unpacks a low-16-bit IEEE-754 half in `u32` to `f32` via hardware `UnpackHalf2x16`.
    fn f16_bits_to_f32(&mut self, half_u32: u32) -> u32 {
        let mask = self.const_u32(0xFFFF);
        let masked = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u32, masked, half_u32, mask],
        );
        let vec2 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_EXT_INST,
            &[
                self.ty_v2f32,
                vec2,
                self.glsl_ext_id,
                GLSL_UNPACK_HALF_2X16,
                masked,
            ],
        );
        let f = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_f32, f, vec2, 0],
        );
        f
    }

    /// Packs `f32` into low 16 bits of `u32` (IEEE-754 half) via hardware `PackHalf2x16`.
    fn f32_to_f16_bits(&mut self, f_val: u32) -> u32 {
        let zero = self.const_f32(0.0);
        let vec2 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v2f32, vec2, f_val, zero],
        );
        let packed = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_EXT_INST,
            &[
                self.ty_u32,
                packed,
                self.glsl_ext_id,
                GLSL_PACK_HALF_2X16,
                vec2,
            ],
        );
        let mask = self.const_u32(0xFFFF);
        let res = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u32, res, packed, mask],
        );
        res
    }

    fn resolve_local_word_ptr(&mut self, base: &str, offset: i64, line: usize) -> PtxResult<u32> {
        let Some(var_local) = self.var_local else {
            return Err(PtxError::SemanticError {
                msg: format!("local memory access without .local declaration at line {line}"),
            });
        };
        let byte_off32 = if let Some(&sym_off) = self.local_byte_offsets.get(base) {
            self.const_u32(sym_off)
        } else {
            let &(_, rty) = self
                .reg_vars
                .get(base)
                .ok_or_else(|| PtxError::SemanticError {
                    msg: format!("unknown local address base `{base}` at line {line}"),
                })?;
            if rty.bit_width() == 32 {
                self.load_reg(base, ValClass::U32, line)?
            } else if rty.bit_width() == 64 {
                let raw64 = self.load_reg(base, ValClass::U64, line)?;
                let trunc = self.alloc_id();
                push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u32, trunc, raw64]);
                trunc
            } else {
                return Err(PtxError::SemanticError {
                    msg: format!("invalid local address register `{base}` at line {line}"),
                });
            }
        };
        let eff_byte = if offset != 0 {
            let off_c = self.const_u32(offset as u32);
            let sum = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u32, sum, byte_off32, off_c],
            );
            sum
        } else {
            byte_off32
        };
        let c2 = self.const_u32(2);
        let word_idx = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u32, word_idx, eff_byte, c2],
        );
        let elem_ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_ACCESS_CHAIN,
            &[self.ptr_fn_u32, elem_ptr, var_local, word_idx],
        );
        Ok(elem_ptr)
    }

    fn load_global_typed(
        &mut self,
        base: &str,
        offset: i64,
        ty: PtxType,
        line: usize,
    ) -> PtxResult<(u32, ValClass)> {
        let base64 = self.load_reg(base, ValClass::U64, line)?;
        let eff64 = if offset != 0 {
            let off_c = self.const_u64(offset as u64);
            let sum = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u64, sum, base64, off_c],
            );
            sum
        } else {
            base64
        };
        if matches!(ty, PtxType::U8 | PtxType::S8 | PtxType::B8) {
            let ty_u8 = self.ty_u8.ok_or_else(|| PtxError::SemanticError {
                msg: format!("internal missing u8 type at line {line}"),
            })?;
            let (_, pblk, pelem) = self.psb_u8_blk.ok_or_else(|| PtxError::SemanticError {
                msg: format!("internal missing u8 PSB type at line {line}"),
            })?;
            let blk_ptr = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_CONVERT_U_TO_PTR,
                &[pblk, blk_ptr, eff64],
            );
            let c0 = self.const_u32(0);
            let elem_ptr = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_ACCESS_CHAIN,
                &[pelem, elem_ptr, blk_ptr, c0],
            );
            let raw8 = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_LOAD,
                &[ty_u8, raw8, elem_ptr, MEM_OPERAND_ALIGNED, 1],
            );
            let conv_op = if ty.is_signed_int() {
                OP_SCONVERT
            } else {
                OP_UCONVERT
            };
            let val32 = self.alloc_id();
            push_inst(&mut self.fn_body, conv_op, &[self.ty_u32, val32, raw8]);
            return Ok((val32, ValClass::U32));
        }
        if matches!(
            ty,
            PtxType::U16 | PtxType::S16 | PtxType::B16 | PtxType::F16
        ) {
            let ty_u16 = self.ty_u16.ok_or_else(|| PtxError::SemanticError {
                msg: format!("internal missing u16 type at line {line}"),
            })?;
            let (_, pblk, pelem) = self.psb_u16_blk.ok_or_else(|| PtxError::SemanticError {
                msg: format!("internal missing u16 PSB type at line {line}"),
            })?;
            let blk_ptr = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_CONVERT_U_TO_PTR,
                &[pblk, blk_ptr, eff64],
            );
            let c0 = self.const_u32(0);
            let elem_ptr = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_ACCESS_CHAIN,
                &[pelem, elem_ptr, blk_ptr, c0],
            );
            let raw16 = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_LOAD,
                &[ty_u16, raw16, elem_ptr, MEM_OPERAND_ALIGNED, 2],
            );
            let conv_op = if ty.is_signed_int() {
                OP_SCONVERT
            } else {
                OP_UCONVERT
            };
            let val32 = self.alloc_id();
            push_inst(&mut self.fn_body, conv_op, &[self.ty_u32, val32, raw16]);
            return Ok((val32, ValClass::U32));
        }
        let vc = ValClass::from_ptx(ty)?;
        let (elem_ptr, align) = self.resolve_global_psb_ptr(base, offset, vc, line)?;
        let val = self.alloc_id();
        let spv_ty = self.spirv_type(vc);
        push_inst(
            &mut self.fn_body,
            OP_LOAD,
            &[spv_ty, val, elem_ptr, MEM_OPERAND_ALIGNED, align],
        );
        Ok((val, vc))
    }

    fn store_global_typed(
        &mut self,
        base: &str,
        offset: i64,
        ty: PtxType,
        val: u32,
        line: usize,
    ) -> PtxResult<()> {
        let base64 = self.load_reg(base, ValClass::U64, line)?;
        let eff64 = if offset != 0 {
            let off_c = self.const_u64(offset as u64);
            let sum = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u64, sum, base64, off_c],
            );
            sum
        } else {
            base64
        };
        if matches!(ty, PtxType::U8 | PtxType::S8 | PtxType::B8) {
            let ty_u8 = self.ty_u8.ok_or_else(|| PtxError::SemanticError {
                msg: format!("internal missing u8 type at line {line}"),
            })?;
            let (_, pblk, pelem) = self.psb_u8_blk.ok_or_else(|| PtxError::SemanticError {
                msg: format!("internal missing u8 PSB type at line {line}"),
            })?;
            let blk_ptr = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_CONVERT_U_TO_PTR,
                &[pblk, blk_ptr, eff64],
            );
            let c0 = self.const_u32(0);
            let elem_ptr = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_ACCESS_CHAIN,
                &[pelem, elem_ptr, blk_ptr, c0],
            );
            let v8 = self.alloc_id();
            push_inst(&mut self.fn_body, OP_UCONVERT, &[ty_u8, v8, val]);
            push_inst(
                &mut self.fn_body,
                OP_STORE,
                &[elem_ptr, v8, MEM_OPERAND_ALIGNED, 1],
            );
            return Ok(());
        }
        if matches!(
            ty,
            PtxType::U16 | PtxType::S16 | PtxType::B16 | PtxType::F16
        ) {
            let ty_u16 = self.ty_u16.ok_or_else(|| PtxError::SemanticError {
                msg: format!("internal missing u16 type at line {line}"),
            })?;
            let (_, pblk, pelem) = self.psb_u16_blk.ok_or_else(|| PtxError::SemanticError {
                msg: format!("internal missing u16 PSB type at line {line}"),
            })?;
            let blk_ptr = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_CONVERT_U_TO_PTR,
                &[pblk, blk_ptr, eff64],
            );
            let c0 = self.const_u32(0);
            let elem_ptr = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_ACCESS_CHAIN,
                &[pelem, elem_ptr, blk_ptr, c0],
            );
            let v16 = self.alloc_id();
            push_inst(&mut self.fn_body, OP_UCONVERT, &[ty_u16, v16, val]);
            push_inst(
                &mut self.fn_body,
                OP_STORE,
                &[elem_ptr, v16, MEM_OPERAND_ALIGNED, 2],
            );
            return Ok(());
        }
        let vc = ValClass::from_ptx(ty)?;
        let (elem_ptr, align) = self.resolve_global_psb_ptr(base, offset, vc, line)?;
        push_inst(
            &mut self.fn_body,
            OP_STORE,
            &[elem_ptr, val, MEM_OPERAND_ALIGNED, align],
        );
        Ok(())
    }

    fn load_shift_amount(
        &mut self,
        op: &Operand,
        target_vc: ValClass,
        line: usize,
    ) -> PtxResult<u32> {
        match op {
            Operand::IntLit(v) => match target_vc {
                ValClass::U32 => Ok(self.const_u32(*v as u32)),
                ValClass::U64 => Ok(self.const_u64(*v as u64)),
                _ => self.load_operand(op, target_vc, line),
            },
            Operand::Reg(r) => {
                let &(_, rty) = self
                    .reg_vars
                    .get(r)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("undeclared shift register `{r}` at line {line}"),
                    })?;
                let rvc = ValClass::from_ptx(rty)?;
                let raw = self.load_reg(r, rvc, line)?;
                if rvc == target_vc {
                    Ok(raw)
                } else if rvc == ValClass::U32 && target_vc == ValClass::U64 {
                    let ext = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u64, ext, raw]);
                    Ok(ext)
                } else if rvc == ValClass::U64 && target_vc == ValClass::U32 {
                    let tr = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u32, tr, raw]);
                    Ok(tr)
                } else {
                    Err(PtxError::SemanticError {
                        msg: format!("incompatible shift amount type {rty:?} at line {line}"),
                    })
                }
            }
            _ => self.load_operand(op, target_vc, line),
        }
    }

    fn resolve_global_psb_ptr(
        &mut self,
        base: &str,
        offset: i64,
        vc: ValClass,
        line: usize,
    ) -> PtxResult<(u32, u32)> {
        let base64 = self.load_reg(base, ValClass::U64, line)?;
        let eff64 = if offset != 0 {
            let off_c = self.const_u64(offset as u64);
            let sum = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u64, sum, base64, off_c],
            );
            sum
        } else {
            base64
        };
        let (ptr_blk_ty, ptr_elem_ty, align) = match vc {
            ValClass::U32 => (self.ptr_psb_u32_blk, self.ptr_psb_u32, 4u32),
            ValClass::F32 => (self.ptr_psb_f32_blk, self.ptr_psb_f32, 4u32),
            ValClass::U64 => (self.ptr_psb_u64_blk, self.ptr_psb_u64, 8u32),
            ValClass::F64 => {
                let (_, pblk, pelem) = self.psb_f64_blk.ok_or_else(|| PtxError::SemanticError {
                    msg: format!("internal missing f64 PSB type at line {line}"),
                })?;
                (pblk, pelem, 8u32)
            }
            ValClass::Bool => {
                return Err(PtxError::SemanticError {
                    msg: format!("cannot load/store predicate in global memory at line {line}"),
                });
            }
        };
        let blk_ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_CONVERT_U_TO_PTR,
            &[ptr_blk_ty, blk_ptr, eff64],
        );
        let c0 = self.const_u32(0);
        let elem_ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_ACCESS_CHAIN,
            &[ptr_elem_ty, elem_ptr, blk_ptr, c0],
        );
        Ok((elem_ptr, align))
    }

    fn inst_type(inst: &Instruction) -> PtxResult<PtxType> {
        inst.modifiers
            .iter()
            .rev()
            .find_map(|m| PtxType::from_directive(m))
            .ok_or_else(|| PtxError::SemanticError {
                msg: format!(
                    "instruction `{}` missing type modifier at line {}",
                    inst.opcode, inst.line
                ),
            })
    }

    fn expect_dst_reg(inst: &Instruction) -> PtxResult<&str> {
        match inst.operands.first() {
            Some(Operand::Reg(r)) => Ok(r.as_str()),
            _ => Err(PtxError::SemanticError {
                msg: format!(
                    "instruction `{}` requires destination register at line {}",
                    inst.opcode, inst.line
                ),
            }),
        }
    }

    fn find_back_edge(&self, stmts: &[Statement], label_idx: usize, end: usize) -> Option<usize> {
        let Statement::Label(lbl) = &stmts[label_idx] else {
            return None;
        };
        let mut last_back = None;
        for (j, stmt) in stmts.iter().enumerate().take(end).skip(label_idx + 1) {
            if let Statement::Inst(inst) = stmt
                && inst.opcode == "bra"
                && inst.guard.is_none()
                && matches!(inst.operands.first(), Some(Operand::Symbol(t)) if t == lbl)
            {
                last_back = Some(j);
            }
        }
        last_back
    }

    fn lower_range(
        &mut self,
        stmts: &[Statement],
        start: usize,
        end: usize,
        loop_ctx: Option<LoopContext>,
    ) -> PtxResult<()> {
        let mut i = start;
        while i < end {
            if self.terminated {
                // Skip dead statements until next label boundary in this range.
                if matches!(stmts[i], Statement::Label(_)) {
                    i += 1;
                    continue;
                }
                i += 1;
                continue;
            }
            match &stmts[i] {
                Statement::RegDecl(_) | Statement::SharedDecl(_) | Statement::LocalDecl(_) => {
                    i += 1;
                }
                Statement::Call(c) => {
                    return Err(PtxError::SemanticError {
                        msg: format!("uninlined call to `{}` at line {}", c.callee, c.line),
                    });
                }
                Statement::Label(_) => {
                    if let Some(back_j) = self.find_back_edge(stmts, i, end) {
                        // Structured loop [i ..= back_j]
                        let header_lbl = self.alloc_id();
                        let body_lbl = self.alloc_id();
                        let continue_lbl = self.alloc_id();
                        let exit_lbl = self.alloc_id();
                        let break_target_idx = back_j + 1;

                        push_inst(&mut self.fn_body, OP_BRANCH, &[header_lbl]);
                        push_inst(&mut self.fn_body, OP_LABEL, &[header_lbl]);
                        push_inst(
                            &mut self.fn_body,
                            OP_LOOP_MERGE,
                            &[exit_lbl, continue_lbl, 0],
                        );
                        push_inst(&mut self.fn_body, OP_BRANCH, &[body_lbl]);
                        push_inst(&mut self.fn_body, OP_LABEL, &[body_lbl]);

                        let inner_ctx = LoopContext {
                            header_label: header_lbl,
                            continue_label: continue_lbl,
                            exit_label: exit_lbl,
                            break_target_idx,
                        };
                        self.lower_range(stmts, i + 1, back_j, Some(inner_ctx))?;
                        if !self.terminated {
                            push_inst(&mut self.fn_body, OP_BRANCH, &[continue_lbl]);
                        }
                        push_inst(&mut self.fn_body, OP_LABEL, &[continue_lbl]);
                        push_inst(&mut self.fn_body, OP_BRANCH, &[header_lbl]);
                        push_inst(&mut self.fn_body, OP_LABEL, &[exit_lbl]);
                        self.terminated = false;
                        i = back_j + 1;
                    } else {
                        i += 1;
                    }
                }
                Statement::Inst(inst) => {
                    if inst.opcode == "bra" {
                        let Some(Operand::Symbol(target_lbl)) = inst.operands.first() else {
                            return Err(PtxError::SemanticError {
                                msg: format!("bra requires target label at line {}", inst.line),
                            });
                        };
                        let &target_idx = self.label_indices.get(target_lbl).ok_or_else(|| {
                            PtxError::SemanticError {
                                msg: format!(
                                    "unknown branch target `{target_lbl}` at line {}",
                                    inst.line
                                ),
                            }
                        })?;

                        if let Some(guard) = &inst.guard {
                            let cond = self.load_reg(&guard.reg, ValClass::Bool, inst.line)?;
                            // Case A: Loop break (`@%p bra L_AFTER_LOOP`)
                            if let Some(lc) = loop_ctx
                                && target_idx == lc.break_target_idx
                            {
                                let after_brk = self.alloc_id();
                                push_inst(&mut self.fn_body, OP_SELECTION_MERGE, &[after_brk, 0]);
                                if guard.negated {
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_BRANCH_CONDITIONAL,
                                        &[cond, after_brk, lc.exit_label],
                                    );
                                } else {
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_BRANCH_CONDITIONAL,
                                        &[cond, lc.exit_label, after_brk],
                                    );
                                }
                                push_inst(&mut self.fn_body, OP_LABEL, &[after_brk]);
                                i += 1;
                                continue;
                            }
                            // Case B: Structured forward `if` skip (`@%p bra L_FORWARD`) within [i+1 ..= end]
                            if target_idx > i && target_idx <= end {
                                let then_lbl = self.alloc_id();
                                let merge_lbl = self.alloc_id();
                                push_inst(&mut self.fn_body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
                                if guard.negated {
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_BRANCH_CONDITIONAL,
                                        &[cond, then_lbl, merge_lbl],
                                    );
                                } else {
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_BRANCH_CONDITIONAL,
                                        &[cond, merge_lbl, then_lbl],
                                    );
                                }
                                push_inst(&mut self.fn_body, OP_LABEL, &[then_lbl]);
                                self.terminated = false;
                                self.lower_range(stmts, i + 1, target_idx, loop_ctx)?;
                                if !self.terminated {
                                    push_inst(&mut self.fn_body, OP_BRANCH, &[merge_lbl]);
                                }
                                push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
                                self.terminated = false;
                                i = target_idx;
                                continue;
                            }
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("irreducible conditional branch to `{target_lbl}`"),
                            });
                        } else {
                            // Unconditional branch
                            if let Some(lc) = loop_ctx {
                                if target_idx == lc.break_target_idx {
                                    push_inst(&mut self.fn_body, OP_BRANCH, &[lc.exit_label]);
                                    self.terminated = true;
                                    i += 1;
                                    continue;
                                }
                                if let Some(Statement::Label(hdr_lbl)) = stmts.get(target_idx)
                                    && hdr_lbl == target_lbl
                                    && target_idx < i
                                {
                                    let _ = lc.header_label;
                                    push_inst(&mut self.fn_body, OP_BRANCH, &[lc.continue_label]);
                                    self.terminated = true;
                                    i += 1;
                                    continue;
                                }
                            }
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!(
                                    "irreducible unconditional branch to `{target_lbl}`"
                                ),
                            });
                        }
                    } else {
                        self.lower_plain_inst(inst)?;
                        i += 1;
                    }
                }
            }
        }
        Ok(())
    }

    fn lower_plain_inst(&mut self, inst: &Instruction) -> PtxResult<()> {
        if WARP32_OPCODES.contains(&inst.opcode.as_str()) {
            return Err(PtxError::UnsupportedWarpOperation {
                line: inst.line,
                opcode: inst.opcode.clone(),
            });
        }
        // Full structured predication for non-branch instructions (`@%p <inst>` / `@!%p <inst>`).
        if let Some(guard) = &inst.guard {
            let cond = self.load_reg(&guard.reg, ValClass::Bool, inst.line)?;
            let then_lbl = self.alloc_id();
            let merge_lbl = self.alloc_id();
            push_inst(&mut self.fn_body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
            if guard.negated {
                push_inst(
                    &mut self.fn_body,
                    OP_BRANCH_CONDITIONAL,
                    &[cond, merge_lbl, then_lbl],
                );
            } else {
                push_inst(
                    &mut self.fn_body,
                    OP_BRANCH_CONDITIONAL,
                    &[cond, then_lbl, merge_lbl],
                );
            }
            push_inst(&mut self.fn_body, OP_LABEL, &[then_lbl]);
            let unguarded = Instruction {
                line: inst.line,
                guard: None,
                opcode: inst.opcode.clone(),
                modifiers: inst.modifiers.clone(),
                operands: inst.operands.clone(),
            };
            let prev_term = self.terminated;
            self.terminated = false;
            self.lower_plain_inst(&unguarded)?;
            if !self.terminated {
                push_inst(&mut self.fn_body, OP_BRANCH, &[merge_lbl]);
            }
            push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
            self.terminated = prev_term;
            return Ok(());
        }

        match inst.opcode.as_str() {
            "mov" | "cvta" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let src = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!(
                            "{} missing source operand at line {}",
                            inst.opcode, inst.line
                        ),
                    })?;
                let val = if ty == PtxType::F16
                    && let Operand::FloatLit(fv) = src
                {
                    let f32_c = self.const_f32(*fv as f32);
                    self.f32_to_f16_bits(f32_c)
                } else {
                    self.load_operand(src, vc, inst.line)?
                };
                self.store_reg(&dst, val, vc, inst.line)?;
            }
            "ld" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst_regs: Vec<String> = match inst.operands.first() {
                    Some(Operand::Reg(r)) => vec![r.clone()],
                    Some(Operand::Vector(elems)) => elems
                        .iter()
                        .map(|e| match e {
                            Operand::Reg(r) => Ok(r.clone()),
                            _ => Err(PtxError::SemanticError {
                                msg: format!(
                                    "ld vector destination requires registers at line {}",
                                    inst.line
                                ),
                            }),
                        })
                        .collect::<PtxResult<Vec<_>>>()?,
                    _ => {
                        return Err(PtxError::SemanticError {
                            msg: format!("ld requires destination register at line {}", inst.line),
                        });
                    }
                };
                let addr = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("ld missing address operand at line {}", inst.line),
                    })?;
                if inst.modifiers.iter().any(|m| m == ".param") {
                    let Operand::Address { base, offset } = addr else {
                        return Err(PtxError::SemanticError {
                            msg: format!("ld.param expects [param_name] at line {}", inst.line),
                        });
                    };
                    if *offset != 0 || dst_regs.len() != 1 {
                        return Err(PtxError::UnsupportedInstruction {
                            line: inst.line,
                            opcode: "ld.param+offset".to_string(),
                        });
                    }
                    let &(member_idx, pty) =
                        self.param_info
                            .get(base)
                            .ok_or_else(|| PtxError::SemanticError {
                                msg: format!(
                                    "unknown kernel parameter `{base}` at line {}",
                                    inst.line
                                ),
                            })?;
                    let pvc = ValClass::from_ptx(pty)?;
                    let var_pc = self.var_pc.ok_or_else(|| PtxError::SemanticError {
                        msg: "internal missing push constant var".to_string(),
                    })?;
                    let ptr_pc_ty = match pvc {
                        ValClass::U32 => self.ptr_pc_u32,
                        ValClass::U64 => self.ptr_pc_u64,
                        ValClass::F32 => self.ptr_pc_f32,
                        ValClass::F64 => self.ptr_pc_f64,
                        ValClass::Bool => None,
                    }
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("unsupported param type {pty:?} at line {}", inst.line),
                    })?;
                    let idx_c = self.const_u32(member_idx);
                    let ptr = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_ACCESS_CHAIN,
                        &[ptr_pc_ty, ptr, var_pc, idx_c],
                    );
                    let val = self.alloc_id();
                    let spv_ty = self.spirv_type(pvc);
                    push_inst(&mut self.fn_body, OP_LOAD, &[spv_ty, val, ptr]);
                    self.store_reg(&dst_regs[0], val, pvc, inst.line)?;
                } else if inst.modifiers.iter().any(|m| m == ".global") {
                    let Operand::Address { base, offset } = addr else {
                        return Err(PtxError::SemanticError {
                            msg: format!("ld.global expects [%rd] at line {}", inst.line),
                        });
                    };
                    let stride = i64::from(ty.byte_size());
                    for (lane, dst_r) in dst_regs.iter().enumerate() {
                        let lane_off = *offset + (lane as i64) * stride;
                        let (val, loaded_vc) =
                            self.load_global_typed(base, lane_off, ty, inst.line)?;
                        self.store_reg(dst_r, val, loaded_vc, inst.line)?;
                    }
                } else if inst.modifiers.iter().any(|m| m == ".shared") {
                    let Operand::Address { base, offset } = addr else {
                        return Err(PtxError::SemanticError {
                            msg: format!("ld.shared expects [addr] at line {}", inst.line),
                        });
                    };
                    if vc != ValClass::U32 && vc != ValClass::F32 {
                        return Err(PtxError::UnsupportedInstruction {
                            line: inst.line,
                            opcode: format!("ld.shared{ty:?}"),
                        });
                    }
                    let stride = i64::from(ty.byte_size());
                    for (lane, dst_r) in dst_regs.iter().enumerate() {
                        let lane_off = *offset + (lane as i64) * stride;
                        let elem_ptr = self.resolve_shared_word_ptr(base, lane_off, inst.line)?;
                        let raw = self.alloc_id();
                        push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, raw, elem_ptr]);
                        let val = self.convert_value(raw, ValClass::U32, vc, inst.line)?;
                        self.store_reg(dst_r, val, vc, inst.line)?;
                    }
                } else if inst.modifiers.iter().any(|m| m == ".local") {
                    let Operand::Address { base, offset } = addr else {
                        return Err(PtxError::SemanticError {
                            msg: format!("ld.local expects [addr] at line {}", inst.line),
                        });
                    };
                    if vc != ValClass::U32 && vc != ValClass::F32 {
                        return Err(PtxError::UnsupportedInstruction {
                            line: inst.line,
                            opcode: format!("ld.local{ty:?}"),
                        });
                    }
                    let stride = i64::from(ty.byte_size());
                    for (lane, dst_r) in dst_regs.iter().enumerate() {
                        let lane_off = *offset + (lane as i64) * stride;
                        let elem_ptr = self.resolve_local_word_ptr(base, lane_off, inst.line)?;
                        let raw = self.alloc_id();
                        push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, raw, elem_ptr]);
                        let val = self.convert_value(raw, ValClass::U32, vc, inst.line)?;
                        self.store_reg(dst_r, val, vc, inst.line)?;
                    }
                } else {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("ld{}", inst.modifiers.concat()),
                    });
                }
            }
            "st" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let is_global = inst.modifiers.iter().any(|m| m == ".global");
                let is_shared = inst.modifiers.iter().any(|m| m == ".shared");
                let is_local = inst.modifiers.iter().any(|m| m == ".local");
                if !is_global && !is_shared && !is_local {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("st{}", inst.modifiers.concat()),
                    });
                }
                let Some(Operand::Address { base, offset }) = inst.operands.first() else {
                    return Err(PtxError::SemanticError {
                        msg: format!("st expects [addr] at line {}", inst.line),
                    });
                };
                let src_ops: Vec<Operand> = match inst.operands.get(1) {
                    Some(Operand::Vector(elems)) => elems.clone(),
                    Some(single) => vec![single.clone()],
                    None => {
                        return Err(PtxError::SemanticError {
                            msg: format!("st missing value operand at line {}", inst.line),
                        });
                    }
                };
                let stride = i64::from(ty.byte_size());
                if is_shared {
                    if vc != ValClass::U32 && vc != ValClass::F32 {
                        return Err(PtxError::UnsupportedInstruction {
                            line: inst.line,
                            opcode: format!("st.shared{ty:?}"),
                        });
                    }
                    for (lane, src) in src_ops.iter().enumerate() {
                        let val = self.load_operand(src, vc, inst.line)?;
                        let lane_off = *offset + (lane as i64) * stride;
                        let elem_ptr = self.resolve_shared_word_ptr(base, lane_off, inst.line)?;
                        let raw = self.convert_value(val, vc, ValClass::U32, inst.line)?;
                        push_inst(&mut self.fn_body, OP_STORE, &[elem_ptr, raw]);
                    }
                } else if is_local {
                    if vc != ValClass::U32 && vc != ValClass::F32 {
                        return Err(PtxError::UnsupportedInstruction {
                            line: inst.line,
                            opcode: format!("st.local{ty:?}"),
                        });
                    }
                    for (lane, src) in src_ops.iter().enumerate() {
                        let val = self.load_operand(src, vc, inst.line)?;
                        let lane_off = *offset + (lane as i64) * stride;
                        let elem_ptr = self.resolve_local_word_ptr(base, lane_off, inst.line)?;
                        let raw = self.convert_value(val, vc, ValClass::U32, inst.line)?;
                        push_inst(&mut self.fn_body, OP_STORE, &[elem_ptr, raw]);
                    }
                } else {
                    for (lane, src) in src_ops.iter().enumerate() {
                        let val = self.load_operand(src, vc, inst.line)?;
                        let lane_off = *offset + (lane as i64) * stride;
                        self.store_global_typed(base, lane_off, ty, val, inst.line)?;
                    }
                }
            }
            "add" | "sub" | "and" | "or" | "xor" | "shl" | "shr" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("{} missing lhs at line {}", inst.opcode, inst.line),
                    })?;
                let b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("{} missing rhs at line {}", inst.opcode, inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let vb = if matches!(inst.opcode.as_str(), "shl" | "shr") {
                    self.load_shift_amount(b, vc, inst.line)?
                } else {
                    self.load_operand(b, vc, inst.line)?
                };
                if ty == PtxType::F16 && matches!(inst.opcode.as_str(), "add" | "sub") {
                    let fa = self.f16_bits_to_f32(va);
                    let fb = self.f16_bits_to_f32(vb);
                    let fres = self.alloc_id();
                    let op = if inst.opcode == "add" {
                        OP_FADD
                    } else {
                        OP_FSUB
                    };
                    push_inst(&mut self.fn_body, op, &[self.ty_f32, fres, fa, fb]);
                    let hres = self.f32_to_f16_bits(fres);
                    self.store_reg(&dst, hres, ValClass::U32, inst.line)?;
                } else {
                    let op = match (inst.opcode.as_str(), ty.is_float(), ty.is_signed_int()) {
                        ("add", true, _) => OP_FADD,
                        ("add", false, _) => OP_IADD,
                        ("sub", true, _) => OP_FSUB,
                        ("sub", false, _) => OP_ISUB,
                        ("and", false, _) => OP_BITWISE_AND,
                        ("or", false, _) => OP_BITWISE_OR,
                        ("xor", false, _) => OP_BITWISE_XOR,
                        ("shl", false, _) => OP_SHIFT_LEFT_LOGICAL,
                        ("shr", false, true) => OP_SHIFT_RIGHT_ARITHMETIC,
                        ("shr", false, false) => OP_SHIFT_RIGHT_LOGICAL,
                        _ => {
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("{}{}", inst.opcode, inst.modifiers.concat()),
                            });
                        }
                    };
                    let res = self.alloc_id();
                    let spv_ty = self.spirv_type(vc);
                    push_inst(&mut self.fn_body, op, &[spv_ty, res, va, vb]);
                    self.store_reg(&dst, res, vc, inst.line)?;
                }
            }
            "mul" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("mul missing lhs at line {}", inst.line),
                    })?;
                let b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("mul missing rhs at line {}", inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let vb = self.load_operand(b, vc, inst.line)?;
                if inst.modifiers.iter().any(|m| m == ".wide") {
                    let conv_op = match ty {
                        PtxType::U32 => OP_UCONVERT,
                        PtxType::S32 => OP_SCONVERT,
                        _ => {
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("mul{}", inst.modifiers.concat()),
                            });
                        }
                    };
                    let ea = self.alloc_id();
                    let eb = self.alloc_id();
                    let res = self.alloc_id();
                    push_inst(&mut self.fn_body, conv_op, &[self.ty_u64, ea, va]);
                    push_inst(&mut self.fn_body, conv_op, &[self.ty_u64, eb, vb]);
                    push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u64, res, ea, eb]);
                    self.store_reg(&dst, res, ValClass::U64, inst.line)?;
                } else if ty == PtxType::F16 {
                    let fa = self.f16_bits_to_f32(va);
                    let fb = self.f16_bits_to_f32(vb);
                    let fres = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_FMUL, &[self.ty_f32, fres, fa, fb]);
                    let hres = self.f32_to_f16_bits(fres);
                    self.store_reg(&dst, hres, ValClass::U32, inst.line)?;
                } else {
                    let op = if ty.is_float() { OP_FMUL } else { OP_IMUL };
                    let res = self.alloc_id();
                    let spv_ty = self.spirv_type(vc);
                    push_inst(&mut self.fn_body, op, &[spv_ty, res, va, vb]);
                    self.store_reg(&dst, res, vc, inst.line)?;
                }
            }
            "mad" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("mad missing operand a at line {}", inst.line),
                    })?;
                let b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("mad missing operand b at line {}", inst.line),
                    })?;
                let c = inst
                    .operands
                    .get(3)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("mad missing operand c at line {}", inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let vb = self.load_operand(b, vc, inst.line)?;
                if inst.modifiers.iter().any(|m| m == ".wide") {
                    let conv_op = match ty {
                        PtxType::U32 => OP_UCONVERT,
                        PtxType::S32 => OP_SCONVERT,
                        _ => {
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("mad{}", inst.modifiers.concat()),
                            });
                        }
                    };
                    let vc64 = self.load_operand(c, ValClass::U64, inst.line)?;
                    let ea = self.alloc_id();
                    let eb = self.alloc_id();
                    let prod = self.alloc_id();
                    let res = self.alloc_id();
                    push_inst(&mut self.fn_body, conv_op, &[self.ty_u64, ea, va]);
                    push_inst(&mut self.fn_body, conv_op, &[self.ty_u64, eb, vb]);
                    push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u64, prod, ea, eb]);
                    push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u64, res, prod, vc64]);
                    self.store_reg(&dst, res, ValClass::U64, inst.line)?;
                } else {
                    let vc_id = self.load_operand(c, vc, inst.line)?;
                    let spv_ty = self.spirv_type(vc);
                    let prod = self.alloc_id();
                    let res = self.alloc_id();
                    let (mul_op, add_op) = if ty.is_float() {
                        (OP_FMUL, OP_FADD)
                    } else {
                        (OP_IMUL, OP_IADD)
                    };
                    push_inst(&mut self.fn_body, mul_op, &[spv_ty, prod, va, vb]);
                    push_inst(&mut self.fn_body, add_op, &[spv_ty, res, prod, vc_id]);
                    self.store_reg(&dst, res, vc, inst.line)?;
                }
            }
            "fma" => {
                let ty = Self::inst_type(inst)?;
                if !ty.is_float() {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("fma{}", inst.modifiers.concat()),
                    });
                }
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("fma missing a at line {}", inst.line),
                    })?;
                let b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("fma missing b at line {}", inst.line),
                    })?;
                let c = inst
                    .operands
                    .get(3)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("fma missing c at line {}", inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let vb = self.load_operand(b, vc, inst.line)?;
                let vc_id = self.load_operand(c, vc, inst.line)?;
                if ty == PtxType::F16 {
                    let fa = self.f16_bits_to_f32(va);
                    let fb = self.f16_bits_to_f32(vb);
                    let fc = self.f16_bits_to_f32(vc_id);
                    let fres = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[self.ty_f32, fres, self.glsl_ext_id, GLSL_FMA, fa, fb, fc],
                    );
                    let hres = self.f32_to_f16_bits(fres);
                    self.store_reg(&dst, hres, ValClass::U32, inst.line)?;
                } else {
                    let spv_ty = self.spirv_type(vc);
                    let res = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[spv_ty, res, self.glsl_ext_id, GLSL_FMA, va, vb, vc_id],
                    );
                    self.store_reg(&dst, res, vc, inst.line)?;
                }
            }
            "div" | "rem" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("{} missing lhs at line {}", inst.opcode, inst.line),
                    })?;
                let b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("{} missing rhs at line {}", inst.opcode, inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let vb = self.load_operand(b, vc, inst.line)?;
                let op = match (inst.opcode.as_str(), ty.is_float(), ty.is_signed_int()) {
                    ("div", true, _) => OP_FDIV,
                    ("div", false, true) => OP_SDIV,
                    ("div", false, false) => OP_UDIV,
                    ("rem", false, true) => OP_SREM,
                    ("rem", false, false) => OP_UMOD,
                    _ => {
                        return Err(PtxError::UnsupportedInstruction {
                            line: inst.line,
                            opcode: format!("{}{}", inst.opcode, inst.modifiers.concat()),
                        });
                    }
                };
                let spv_ty = self.spirv_type(vc);
                let res = self.alloc_id();
                push_inst(&mut self.fn_body, op, &[spv_ty, res, va, vb]);
                self.store_reg(&dst, res, vc, inst.line)?;
            }
            "neg" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("neg missing operand at line {}", inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let op = if ty.is_float() {
                    OP_FNEGATE
                } else {
                    OP_SNEGATE
                };
                let spv_ty = self.spirv_type(vc);
                let res = self.alloc_id();
                push_inst(&mut self.fn_body, op, &[spv_ty, res, va]);
                self.store_reg(&dst, res, vc, inst.line)?;
            }
            "abs" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("abs missing operand at line {}", inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let ext_op = if ty.is_float() { GLSL_FABS } else { GLSL_SABS };
                let spv_ty = self.spirv_type(vc);
                let res = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_EXT_INST,
                    &[spv_ty, res, self.glsl_ext_id, ext_op, va],
                );
                self.store_reg(&dst, res, vc, inst.line)?;
            }
            "min" | "max" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("{} missing lhs at line {}", inst.opcode, inst.line),
                    })?;
                let b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("{} missing rhs at line {}", inst.opcode, inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let vb = self.load_operand(b, vc, inst.line)?;
                let ext_op = match (inst.opcode.as_str(), ty.is_float(), ty.is_signed_int()) {
                    ("min", true, _) => GLSL_FMIN,
                    ("min", false, true) => GLSL_SMIN,
                    ("min", false, false) => GLSL_UMIN,
                    ("max", true, _) => GLSL_FMAX,
                    ("max", false, true) => GLSL_SMAX,
                    _ => GLSL_UMAX,
                };
                let spv_ty = self.spirv_type(vc);
                let res = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_EXT_INST,
                    &[spv_ty, res, self.glsl_ext_id, ext_op, va, vb],
                );
                self.store_reg(&dst, res, vc, inst.line)?;
            }
            "sqrt" | "rsqrt" | "ex2" | "rcp" | "lg2" | "sin" | "cos" => {
                let ty = Self::inst_type(inst)?;
                if ty != PtxType::F32 {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("{}{}", inst.opcode, inst.modifiers.concat()),
                    });
                }
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("{} missing operand at line {}", inst.opcode, inst.line),
                    })?;
                let va = self.load_operand(a, ValClass::F32, inst.line)?;
                let res = self.alloc_id();
                if inst.opcode == "rcp" {
                    let one = self.const_f32(1.0);
                    push_inst(&mut self.fn_body, OP_FDIV, &[self.ty_f32, res, one, va]);
                } else {
                    let ext_op = match inst.opcode.as_str() {
                        "sqrt" => GLSL_SQRT,
                        "rsqrt" => GLSL_INVERSE_SQRT,
                        "lg2" => GLSL_LOG2,
                        "sin" => GLSL_SIN,
                        "cos" => GLSL_COS,
                        _ => GLSL_EXP2,
                    };
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[self.ty_f32, res, self.glsl_ext_id, ext_op, va],
                    );
                }
                self.store_reg(&dst, res, ValClass::F32, inst.line)?;
            }
            "not" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("not missing operand at line {}", inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let res = self.alloc_id();
                let spv_ty = self.spirv_type(vc);
                let op = if vc == ValClass::Bool {
                    OP_LOGICAL_NOT
                } else {
                    OP_NOT
                };
                push_inst(&mut self.fn_body, op, &[spv_ty, res, va]);
                self.store_reg(&dst, res, vc, inst.line)?;
            }
            "selp" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("selp missing true-operand at line {}", inst.line),
                    })?;
                let b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("selp missing false-operand at line {}", inst.line),
                    })?;
                let p = inst
                    .operands
                    .get(3)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("selp missing predicate at line {}", inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let vb = self.load_operand(b, vc, inst.line)?;
                let vp = self.load_operand(p, ValClass::Bool, inst.line)?;
                let spv_ty = self.spirv_type(vc);
                let res = self.alloc_id();
                push_inst(&mut self.fn_body, OP_SELECT, &[spv_ty, res, vp, va, vb]);
                self.store_reg(&dst, res, vc, inst.line)?;
            }
            "cvt" => {
                let tys: Vec<PtxType> = inst
                    .modifiers
                    .iter()
                    .filter_map(|m| PtxType::from_directive(m))
                    .collect();
                if tys.len() < 2 {
                    return Err(PtxError::SemanticError {
                        msg: format!("cvt requires dst and src types at line {}", inst.line),
                    });
                }
                let (dst_ty, src_ty) = (tys[tys.len() - 2], tys[tys.len() - 1]);
                let dvc = ValClass::from_ptx(dst_ty)?;
                let svc = ValClass::from_ptx(src_ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let src = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("cvt missing source at line {}", inst.line),
                    })?;
                let vs = self.load_operand(src, svc, inst.line)?;
                let res = if src_ty == PtxType::F16 && dst_ty == PtxType::F32 {
                    self.f16_bits_to_f32(vs)
                } else if src_ty == PtxType::F32 && dst_ty == PtxType::F16 {
                    self.f32_to_f16_bits(vs)
                } else if src_ty == PtxType::F16 && dst_ty == PtxType::F64 {
                    let f32_v = self.f16_bits_to_f32(vs);
                    let tmp = self.alloc_id();
                    let dst_spv = self.spirv_type(dvc);
                    push_inst(&mut self.fn_body, OP_FCONVERT, &[dst_spv, tmp, f32_v]);
                    tmp
                } else if src_ty == PtxType::F64 && dst_ty == PtxType::F16 {
                    let f32_v = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_FCONVERT, &[self.ty_f32, f32_v, vs]);
                    self.f32_to_f16_bits(f32_v)
                } else if dvc == svc {
                    vs
                } else {
                    let op = match (src_ty.is_float(), dst_ty.is_float()) {
                        (false, true) => {
                            if src_ty.is_signed_int() {
                                OP_CONVERT_S_TO_F
                            } else {
                                OP_CONVERT_U_TO_F
                            }
                        }
                        (true, false) => {
                            if dst_ty.is_signed_int() {
                                OP_CONVERT_F_TO_S
                            } else {
                                OP_CONVERT_F_TO_U
                            }
                        }
                        (true, true) => OP_FCONVERT,
                        (false, false) => {
                            if src_ty.is_signed_int() && dst_ty.bit_width() > src_ty.bit_width() {
                                OP_SCONVERT
                            } else {
                                OP_UCONVERT
                            }
                        }
                    };
                    let tmp = self.alloc_id();
                    let dst_spv = self.spirv_type(dvc);
                    push_inst(&mut self.fn_body, op, &[dst_spv, tmp, vs]);
                    tmp
                };
                self.store_reg(&dst, res, dvc, inst.line)?;
            }
            "atom" => {
                let ty = Self::inst_type(inst)?;
                if ty.is_float() || ty.bit_width() != 32 {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("atom{}", inst.modifiers.concat()),
                    });
                }
                let is_shared = inst.modifiers.iter().any(|m| m == ".shared");
                let atomic_op = if inst.modifiers.iter().any(|m| m == ".add") {
                    OP_ATOMIC_IADD
                } else if inst.modifiers.iter().any(|m| m == ".min") {
                    if ty.is_signed_int() {
                        OP_ATOMIC_SMIN
                    } else {
                        OP_ATOMIC_UMIN
                    }
                } else if inst.modifiers.iter().any(|m| m == ".max") {
                    if ty.is_signed_int() {
                        OP_ATOMIC_SMAX
                    } else {
                        OP_ATOMIC_UMAX
                    }
                } else if inst.modifiers.iter().any(|m| m == ".exch") {
                    OP_ATOMIC_EXCHANGE
                } else {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("atom{}", inst.modifiers.concat()),
                    });
                };
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let Some(Operand::Address { base, offset }) = inst.operands.get(1) else {
                    return Err(PtxError::SemanticError {
                        msg: format!("atom expects [addr] at line {}", inst.line),
                    });
                };
                let val_op = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("atom missing value operand at line {}", inst.line),
                    })?;
                let val = self.load_operand(val_op, ValClass::U32, inst.line)?;
                let (ptr_id, scope_c) = if is_shared {
                    let p = self.resolve_shared_word_ptr(base, *offset, inst.line)?;
                    (p, self.const_u32(SCOPE_WORKGROUP))
                } else {
                    let (p, _) =
                        self.resolve_global_psb_ptr(base, *offset, ValClass::U32, inst.line)?;
                    (p, self.const_u32(SCOPE_DEVICE))
                };
                let sem_c = self.const_u32(SEMANTICS_NONE);
                let res = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    atomic_op,
                    &[self.ty_u32, res, ptr_id, scope_c, sem_c, val],
                );
                self.store_reg(&dst, res, ValClass::U32, inst.line)?;
            }
            "setp" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
                let cmp_mod = inst.modifiers.first().map(String::as_str).ok_or_else(|| {
                    PtxError::SemanticError {
                        msg: format!("setp missing comparison modifier at line {}", inst.line),
                    }
                })?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("setp missing lhs at line {}", inst.line),
                    })?;
                let b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("setp missing rhs at line {}", inst.line),
                    })?;
                let va = self.load_operand(a, vc, inst.line)?;
                let vb = self.load_operand(b, vc, inst.line)?;
                let op = if ty.is_float() {
                    match cmp_mod {
                        ".eq" => OP_FORD_EQUAL,
                        ".ne" => OP_FORD_NOT_EQUAL,
                        ".lt" => OP_FORD_LESS_THAN,
                        ".le" => OP_FORD_LESS_THAN_EQUAL,
                        ".gt" => OP_FORD_GREATER_THAN,
                        ".ge" => OP_FORD_GREATER_THAN_EQUAL,
                        _ => {
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("setp{cmp_mod}"),
                            });
                        }
                    }
                } else {
                    match (cmp_mod, ty.is_signed_int()) {
                        (".eq", _) => OP_IEQUAL,
                        (".ne", _) => OP_INOT_EQUAL,
                        (".lt", true) => OP_SLESS_THAN,
                        (".le", true) => OP_SLESS_THAN_EQUAL,
                        (".gt", true) => OP_SGREATER_THAN,
                        (".ge", true) => OP_SGREATER_THAN_EQUAL,
                        (".lt", false) => OP_ULESS_THAN,
                        (".le", false) => OP_ULESS_THAN_EQUAL,
                        (".gt", false) => OP_UGREATER_THAN,
                        (".ge", false) => OP_UGREATER_THAN_EQUAL,
                        _ => {
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("setp{cmp_mod}"),
                            });
                        }
                    }
                };
                let pred = self.alloc_id();
                push_inst(&mut self.fn_body, op, &[self.ty_bool, pred, va, vb]);
                self.store_reg(&dst, pred, ValClass::Bool, inst.line)?;
            }
            "bar" => {
                if inst.modifiers.iter().any(|m| m == ".warp")
                    && inst.modifiers.iter().any(|m| m == ".sync")
                {
                    let mask_op = inst
                        .operands
                        .first()
                        .ok_or_else(|| PtxError::SemanticError {
                            msg: format!(
                                "bar.warp.sync missing membermask operand at line {}",
                                inst.line
                            ),
                        })?;
                    let _ = self.load_operand(mask_op, ValClass::U32, inst.line)?;
                    self.ensure_subgroup_init();
                    let scope = self.const_u32(SCOPE_SUBGROUP);
                    let sem = self.const_u32(SEMANTICS_ACQ_REL_SUBGROUP);
                    push_inst(&mut self.fn_body, OP_CONTROL_BARRIER, &[scope, scope, sem]);
                } else if inst.modifiers.iter().any(|m| m == ".sync") {
                    let scope = self.const_u32(SCOPE_WORKGROUP);
                    let sem = self.const_u32(SEMANTICS_ACQ_REL_WORKGROUP);
                    push_inst(&mut self.fn_body, OP_CONTROL_BARRIER, &[scope, scope, sem]);
                } else {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("bar{}", inst.modifiers.concat()),
                    });
                }
            }
            "activemask" => {
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let ctrue = self.const_bool(true);
                let active = self.emit_warp32_ballot(ctrue);
                self.store_reg(&dst, active, ValClass::U32, inst.line)?;
            }
            "vote" => {
                if !inst.modifiers.iter().any(|m| m == ".sync") {
                    return Err(PtxError::UnsupportedWarpOperation {
                        line: inst.line,
                        opcode: format!("vote{}", inst.modifiers.concat()),
                    });
                }
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let pred_op = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("vote.sync missing predicate operand at line {}", inst.line),
                    })?;
                let mask_op = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("vote.sync missing membermask operand at line {}", inst.line),
                    })?;
                let vp = self.load_operand(pred_op, ValClass::Bool, inst.line)?;
                let vmask = self.load_operand(mask_op, ValClass::U32, inst.line)?;
                let ballot_p = self.emit_warp32_ballot(vp);
                let masked = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, masked, ballot_p, vmask],
                );
                let c0 = self.const_u32(0);

                if inst.modifiers.iter().any(|m| m == ".ballot") {
                    self.store_reg(&dst, masked, ValClass::U32, inst.line)?;
                } else if inst.modifiers.iter().any(|m| m == ".any") {
                    let res = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_INOT_EQUAL,
                        &[self.ty_bool, res, masked, c0],
                    );
                    self.store_reg(&dst, res, ValClass::Bool, inst.line)?;
                } else if inst.modifiers.iter().any(|m| m == ".all") {
                    let ctrue = self.const_bool(true);
                    let active = self.emit_warp32_ballot(ctrue);
                    let part = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, part, active, vmask],
                    );
                    let res = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_IEQUAL,
                        &[self.ty_bool, res, masked, part],
                    );
                    self.store_reg(&dst, res, ValClass::Bool, inst.line)?;
                } else if inst.modifiers.iter().any(|m| m == ".uni") {
                    let ctrue = self.const_bool(true);
                    let active = self.emit_warp32_ballot(ctrue);
                    let part = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, part, active, vmask],
                    );
                    let is_zero = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_IEQUAL,
                        &[self.ty_bool, is_zero, masked, c0],
                    );
                    let is_all = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_IEQUAL,
                        &[self.ty_bool, is_all, masked, part],
                    );
                    let res = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_LOGICAL_OR,
                        &[self.ty_bool, res, is_zero, is_all],
                    );
                    self.store_reg(&dst, res, ValClass::Bool, inst.line)?;
                } else {
                    return Err(PtxError::UnsupportedWarpOperation {
                        line: inst.line,
                        opcode: format!("vote{}", inst.modifiers.concat()),
                    });
                }
            }
            "shfl" => {
                if !inst.modifiers.iter().any(|m| m == ".sync") {
                    return Err(PtxError::UnsupportedWarpOperation {
                        line: inst.line,
                        opcode: format!("shfl{}", inst.modifiers.concat()),
                    });
                }
                let mode = if inst.modifiers.iter().any(|m| m == ".idx") {
                    "idx"
                } else if inst.modifiers.iter().any(|m| m == ".up") {
                    "up"
                } else if inst.modifiers.iter().any(|m| m == ".down") {
                    "down"
                } else if inst.modifiers.iter().any(|m| m == ".bfly") {
                    "bfly"
                } else {
                    return Err(PtxError::UnsupportedWarpOperation {
                        line: inst.line,
                        opcode: format!("shfl{}", inst.modifiers.concat()),
                    });
                };
                let (dst_val, dst_pred) = match inst.operands.first() {
                    Some(Operand::Reg(r)) => (Some(r.clone()), None),
                    Some(Operand::PairedDst { val, pred }) => (
                        if val == "_" { None } else { Some(val.clone()) },
                        if pred == "_" {
                            None
                        } else {
                            Some(pred.clone())
                        },
                    ),
                    Some(Operand::Symbol(s)) if s == "_" => (None, None),
                    _ => {
                        return Err(PtxError::SemanticError {
                            msg: format!(
                                "shfl.sync requires destination register d[|p] at line {}",
                                inst.line
                            ),
                        });
                    }
                };
                let op_a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("shfl.sync missing source operand a at line {}", inst.line),
                    })?;
                let op_b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!(
                            "shfl.sync missing offset/idx operand b at line {}",
                            inst.line
                        ),
                    })?;
                let op_c = inst
                    .operands
                    .get(3)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!(
                            "shfl.sync missing clamp/segmask operand c at line {}",
                            inst.line
                        ),
                    })?;
                let op_mask = inst
                    .operands
                    .get(4)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("shfl.sync missing membermask operand at line {}", inst.line),
                    })?;

                let va = self.load_operand(op_a, ValClass::U32, inst.line)?;
                let vb = self.load_operand(op_b, ValClass::U32, inst.line)?;
                let vc = self.load_operand(op_c, ValClass::U32, inst.line)?;
                let _vmask = self.load_operand(op_mask, ValClass::U32, inst.line)?;

                self.ensure_subgroup_init();
                self.uses_subgroup_shuffle = true;
                let (lane32, half_base, _) = self.emit_warp32_lane_partition();
                let c8 = self.const_u32(8);
                let c31 = self.const_u32(31);

                let bval = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, bval, vb, c31],
                );
                let cval = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, cval, vc, c31],
                );
                let c_shr = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.ty_u32, c_shr, vc, c8],
                );
                let segmask = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, segmask, c_shr, c31],
                );
                let inv_seg = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_XOR,
                    &[self.ty_u32, inv_seg, segmask, c31],
                );
                let min_lane = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, min_lane, lane32, segmask],
                );
                let c_masked = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, c_masked, cval, inv_seg],
                );
                let max_lane = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_OR,
                    &[self.ty_u32, max_lane, min_lane, c_masked],
                );

                let j = self.alloc_id();
                let pval = self.alloc_id();
                match mode {
                    "up" => {
                        push_inst(&mut self.fn_body, OP_ISUB, &[self.ty_u32, j, lane32, bval]);
                        push_inst(
                            &mut self.fn_body,
                            OP_SGREATER_THAN_EQUAL,
                            &[self.ty_bool, pval, j, max_lane],
                        );
                    }
                    "down" => {
                        push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u32, j, lane32, bval]);
                        push_inst(
                            &mut self.fn_body,
                            OP_ULESS_THAN_EQUAL,
                            &[self.ty_bool, pval, j, max_lane],
                        );
                    }
                    "bfly" => {
                        push_inst(
                            &mut self.fn_body,
                            OP_BITWISE_XOR,
                            &[self.ty_u32, j, lane32, bval],
                        );
                        push_inst(
                            &mut self.fn_body,
                            OP_ULESS_THAN_EQUAL,
                            &[self.ty_bool, pval, j, max_lane],
                        );
                    }
                    _ => {
                        let b_masked = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_BITWISE_AND,
                            &[self.ty_u32, b_masked, bval, inv_seg],
                        );
                        push_inst(
                            &mut self.fn_body,
                            OP_BITWISE_OR,
                            &[self.ty_u32, j, min_lane, b_masked],
                        );
                        push_inst(
                            &mut self.fn_body,
                            OP_ULESS_THAN_EQUAL,
                            &[self.ty_bool, pval, j, max_lane],
                        );
                    }
                }

                let src_lane32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[self.ty_u32, src_lane32, pval, j, lane32],
                );
                let src_hw = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_OR,
                    &[self.ty_u32, src_hw, half_base, src_lane32],
                );
                let scope_sg = self.const_u32(SCOPE_SUBGROUP);
                let res = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                    &[self.ty_u32, res, scope_sg, va, src_hw],
                );

                if let Some(d) = dst_val {
                    self.store_reg(&d, res, ValClass::U32, inst.line)?;
                }
                if let Some(p) = dst_pred {
                    self.store_reg(&p, pval, ValClass::Bool, inst.line)?;
                }
            }
            "dp4a" => {
                let tys: Vec<PtxType> = inst
                    .modifiers
                    .iter()
                    .filter_map(|m| PtxType::from_directive(m))
                    .collect();
                if tys.len() != 2
                    || !matches!(tys[0], PtxType::S32 | PtxType::U32)
                    || !matches!(tys[1], PtxType::S32 | PtxType::U32)
                {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("dp4a{}", inst.modifiers.concat()),
                    });
                }
                let a_signed = tys[0].is_signed_int();
                let b_signed = tys[1].is_signed_int();
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let op_a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("dp4a missing operand a at line {}", inst.line),
                    })?;
                let op_b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("dp4a missing operand b at line {}", inst.line),
                    })?;
                let op_c = inst
                    .operands
                    .get(3)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("dp4a missing accumulator c at line {}", inst.line),
                    })?;
                let va = self.load_operand(op_a, ValClass::U32, inst.line)?;
                let vb = self.load_operand(op_b, ValClass::U32, inst.line)?;
                let mut acc = self.load_operand(op_c, ValClass::U32, inst.line)?;
                for byte_idx in 0..4u32 {
                    let ea = self.extract_byte_i32(va, byte_idx, a_signed);
                    let eb = self.extract_byte_i32(vb, byte_idx, b_signed);
                    let prod = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u32, prod, ea, eb]);
                    let next_acc = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_IADD,
                        &[self.ty_u32, next_acc, acc, prod],
                    );
                    acc = next_acc;
                }
                self.store_reg(&dst, acc, ValClass::U32, inst.line)?;
            }
            "membar" => {
                let scope = if inst.modifiers.iter().any(|m| m == ".cta") {
                    self.const_u32(SCOPE_WORKGROUP)
                } else {
                    self.const_u32(SCOPE_DEVICE)
                };
                let sem = self.const_u32(SEMANTICS_ACQ_REL_UNIFORM_WORKGROUP);
                push_inst(&mut self.fn_body, OP_MEMORY_BARRIER, &[scope, sem]);
            }
            "ret" | "exit" => {
                push_inst(&mut self.fn_body, OP_RETURN, &[]);
                self.terminated = true;
            }
            "popc" => {
                let ty = Self::inst_type(inst)?;
                if !matches!(
                    ty,
                    PtxType::B32
                        | PtxType::U32
                        | PtxType::S32
                        | PtxType::B64
                        | PtxType::U64
                        | PtxType::S64
                ) {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("popc{}", inst.modifiers.concat()),
                    });
                }
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let op_a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("popc missing operand at line {}", inst.line),
                    })?;
                let va = self.load_operand(op_a, vc, inst.line)?;
                let res = if vc == ValClass::U64 {
                    let (lo, hi) = self.split_u64_to_u32(va);
                    let clo = self.alloc_id();
                    let chi = self.alloc_id();
                    let sum = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_BIT_COUNT, &[self.ty_u32, clo, lo]);
                    push_inst(&mut self.fn_body, OP_BIT_COUNT, &[self.ty_u32, chi, hi]);
                    push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u32, sum, clo, chi]);
                    sum
                } else {
                    let c = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_BIT_COUNT, &[self.ty_u32, c, va]);
                    c
                };
                self.store_reg(&dst, res, ValClass::U32, inst.line)?;
            }
            "clz" => {
                let ty = Self::inst_type(inst)?;
                if !matches!(
                    ty,
                    PtxType::B32
                        | PtxType::U32
                        | PtxType::S32
                        | PtxType::B64
                        | PtxType::U64
                        | PtxType::S64
                ) {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("clz{}", inst.modifiers.concat()),
                    });
                }
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let op_a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("clz missing operand at line {}", inst.line),
                    })?;
                let va = self.load_operand(op_a, vc, inst.line)?;
                let res = if vc == ValClass::U64 {
                    let (lo, hi) = self.split_u64_to_u32(va);
                    let clz_hi = self.emit_clz32(hi);
                    let clz_lo = self.emit_clz32(lo);
                    let c0 = self.const_u32(0);
                    let c32 = self.const_u32(32);
                    let hi_zero = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_IEQUAL,
                        &[self.ty_bool, hi_zero, hi, c0],
                    );
                    let lo_plus_32 = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_IADD,
                        &[self.ty_u32, lo_plus_32, clz_lo, c32],
                    );
                    let sel = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SELECT,
                        &[self.ty_u32, sel, hi_zero, lo_plus_32, clz_hi],
                    );
                    sel
                } else {
                    self.emit_clz32(va)
                };
                self.store_reg(&dst, res, ValClass::U32, inst.line)?;
            }
            "brev" => {
                let ty = Self::inst_type(inst)?;
                if !matches!(
                    ty,
                    PtxType::B32
                        | PtxType::U32
                        | PtxType::S32
                        | PtxType::B64
                        | PtxType::U64
                        | PtxType::S64
                ) {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("brev{}", inst.modifiers.concat()),
                    });
                }
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let op_a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("brev missing operand at line {}", inst.line),
                    })?;
                let va = self.load_operand(op_a, vc, inst.line)?;
                let res = if vc == ValClass::U64 {
                    let (lo, hi) = self.split_u64_to_u32(va);
                    let rlo = self.alloc_id();
                    let rhi = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_BIT_REVERSE, &[self.ty_u32, rlo, lo]);
                    push_inst(&mut self.fn_body, OP_BIT_REVERSE, &[self.ty_u32, rhi, hi]);
                    let rlo64 = self.alloc_id();
                    let rhi64 = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u64, rlo64, rlo]);
                    push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u64, rhi64, rhi]);
                    let c32_64 = self.const_u64(32);
                    let upper64 = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SHIFT_LEFT_LOGICAL,
                        &[self.ty_u64, upper64, rlo64, c32_64],
                    );
                    let combined = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_OR,
                        &[self.ty_u64, combined, upper64, rhi64],
                    );
                    combined
                } else {
                    let r = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_BIT_REVERSE, &[self.ty_u32, r, va]);
                    r
                };
                self.store_reg(&dst, res, vc, inst.line)?;
            }
            "bfe" => {
                let ty = Self::inst_type(inst)?;
                if !matches!(
                    ty,
                    PtxType::U32 | PtxType::S32 | PtxType::U64 | PtxType::S64
                ) {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("bfe{}", inst.modifiers.concat()),
                    });
                }
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let op_a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("bfe missing src operand at line {}", inst.line),
                    })?;
                let op_b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("bfe missing pos operand at line {}", inst.line),
                    })?;
                let op_c = inst
                    .operands
                    .get(3)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("bfe missing len operand at line {}", inst.line),
                    })?;
                let va = self.load_operand(op_a, vc, inst.line)?;
                let vb = self.load_operand(op_b, ValClass::U32, inst.line)?;
                let vc_len = self.load_operand(op_c, ValClass::U32, inst.line)?;
                let w = ty.bit_width();
                let msb = w - 1;
                let spv_ty = self.spirv_type(vc);
                let shr_op = if ty.is_signed_int() {
                    OP_SHIFT_RIGHT_ARITHMETIC
                } else {
                    OP_SHIFT_RIGHT_LOGICAL
                };

                let c0 = self.const_u32(0);
                let c255 = self.const_u32(255);
                let cw = self.const_u32(w);
                let cmsb = self.const_u32(msb);
                let pos32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, pos32, vb, c255],
                );
                let len32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, len32, vc_len, c255],
                );
                let c_zero = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_IEQUAL,
                    &[self.ty_bool, c_zero, len32, c0],
                );
                let c_oob = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_UGREATER_THAN_EQUAL,
                    &[self.ty_bool, c_oob, pos32, cw],
                );
                let sum32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_IADD,
                    &[self.ty_u32, sum32, pos32, len32],
                );
                let c_tail = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_UGREATER_THAN_EQUAL,
                    &[self.ty_bool, c_tail, sum32, cw],
                );
                let c_no_mid = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_LOGICAL_OR,
                    &[self.ty_bool, c_no_mid, c_zero, c_tail],
                );
                let safe_pos32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[self.ty_u32, safe_pos32, c_oob, cmsb, pos32],
                );
                let raw_left32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_ISUB,
                    &[self.ty_u32, raw_left32, cw, sum32],
                );
                let safe_left32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[self.ty_u32, safe_left32, c_no_mid, c0, raw_left32],
                );
                let len_ge_w = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_UGREATER_THAN_EQUAL,
                    &[self.ty_bool, len_ge_w, len32, cw],
                );
                let c_no_rshift = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_LOGICAL_OR,
                    &[self.ty_bool, c_no_rshift, c_zero, len_ge_w],
                );
                let raw_rshift32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_ISUB,
                    &[self.ty_u32, raw_rshift32, cw, len32],
                );
                let safe_rshift32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[self.ty_u32, safe_rshift32, c_no_rshift, c0, raw_rshift32],
                );

                let (sp, sl, sr, zero_val, msb_val) = if vc == ValClass::U64 {
                    let sp64 = self.alloc_id();
                    let sl64 = self.alloc_id();
                    let sr64 = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_UCONVERT,
                        &[self.ty_u64, sp64, safe_pos32],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_UCONVERT,
                        &[self.ty_u64, sl64, safe_left32],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_UCONVERT,
                        &[self.ty_u64, sr64, safe_rshift32],
                    );
                    (
                        sp64,
                        sl64,
                        sr64,
                        self.const_u64(0),
                        self.const_u64(u64::from(msb)),
                    )
                } else {
                    (safe_pos32, safe_left32, safe_rshift32, c0, cmsb)
                };

                let arm_oob = if ty.is_signed_int() {
                    let t = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SHIFT_RIGHT_ARITHMETIC,
                        &[spv_ty, t, va, msb_val],
                    );
                    t
                } else {
                    zero_val
                };
                let arm_tail = self.alloc_id();
                push_inst(&mut self.fn_body, shr_op, &[spv_ty, arm_tail, va, sp]);
                let mid_shl = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[spv_ty, mid_shl, va, sl],
                );
                let arm_mid = self.alloc_id();
                push_inst(&mut self.fn_body, shr_op, &[spv_ty, arm_mid, mid_shl, sr]);
                let s1 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[spv_ty, s1, c_tail, arm_tail, arm_mid],
                );
                let s2 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[spv_ty, s2, c_oob, arm_oob, s1],
                );
                let res = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[spv_ty, res, c_zero, zero_val, s2],
                );
                self.store_reg(&dst, res, vc, inst.line)?;
            }
            "bfi" => {
                let ty = Self::inst_type(inst)?;
                if !matches!(
                    ty,
                    PtxType::B32
                        | PtxType::U32
                        | PtxType::S32
                        | PtxType::B64
                        | PtxType::U64
                        | PtxType::S64
                ) {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("bfi{}", inst.modifiers.concat()),
                    });
                }
                let vc = ValClass::from_ptx(ty)?;
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let op_a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("bfi missing insert operand a at line {}", inst.line),
                    })?;
                let op_b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("bfi missing base operand b at line {}", inst.line),
                    })?;
                let op_c = inst
                    .operands
                    .get(3)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("bfi missing pos operand c at line {}", inst.line),
                    })?;
                let op_d = inst
                    .operands
                    .get(4)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("bfi missing len operand d at line {}", inst.line),
                    })?;
                let va = self.load_operand(op_a, vc, inst.line)?;
                let vb = self.load_operand(op_b, vc, inst.line)?;
                let vc_pos = self.load_operand(op_c, ValClass::U32, inst.line)?;
                let vd_len = self.load_operand(op_d, ValClass::U32, inst.line)?;
                let w = ty.bit_width();
                let spv_ty = self.spirv_type(vc);

                let c0 = self.const_u32(0);
                let c1 = self.const_u32(1);
                let c255 = self.const_u32(255);
                let cw = self.const_u32(w);
                let pos32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, pos32, vc_pos, c255],
                );
                let len32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, len32, vd_len, c255],
                );
                let is_oob = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_UGREATER_THAN_EQUAL,
                    &[self.ty_bool, is_oob, pos32, cw],
                );
                let is_len0 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_IEQUAL,
                    &[self.ty_bool, is_len0, len32, c0],
                );
                let is_noop = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_LOGICAL_OR,
                    &[self.ty_bool, is_noop, is_oob, is_len0],
                );
                let safe_pos32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[self.ty_u32, safe_pos32, is_oob, c0, pos32],
                );
                let rem32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_ISUB,
                    &[self.ty_u32, rem32, cw, safe_pos32],
                );
                let len_ge1 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[self.ty_u32, len_ge1, is_len0, c1, len32],
                );
                let cmp_cl = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_ULESS_THAN,
                    &[self.ty_bool, cmp_cl, len_ge1, rem32],
                );
                let clamped32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[self.ty_u32, clamped32, cmp_cl, len_ge1, rem32],
                );
                let w_minus_cl32 = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_ISUB,
                    &[self.ty_u32, w_minus_cl32, cw, clamped32],
                );

                let (sp, wmc, all_ones) = if vc == ValClass::U64 {
                    let sp64 = self.alloc_id();
                    let wmc64 = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_UCONVERT,
                        &[self.ty_u64, sp64, safe_pos32],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_UCONVERT,
                        &[self.ty_u64, wmc64, w_minus_cl32],
                    );
                    (sp64, wmc64, self.const_u64(u64::MAX))
                } else {
                    (safe_pos32, w_minus_cl32, self.const_u32(u32::MAX))
                };

                let mask_low = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[spv_ty, mask_low, all_ones, wmc],
                );
                let field_mask = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[spv_ty, field_mask, mask_low, sp],
                );
                let a_masked = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[spv_ty, a_masked, va, mask_low],
                );
                let inserted = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[spv_ty, inserted, a_masked, sp],
                );
                let inv_mask = self.alloc_id();
                push_inst(&mut self.fn_body, OP_NOT, &[spv_ty, inv_mask, field_mask]);
                let b_cleared = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[spv_ty, b_cleared, vb, inv_mask],
                );
                let modified = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_OR,
                    &[spv_ty, modified, b_cleared, inserted],
                );
                let res = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SELECT,
                    &[spv_ty, res, is_noop, vb, modified],
                );
                self.store_reg(&dst, res, vc, inst.line)?;
            }
            "prmt" => {
                if inst
                    .modifiers
                    .iter()
                    .any(|m| !matches!(m.as_str(), ".b32" | ".u32" | ".s32"))
                {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("prmt{}", inst.modifiers.concat()),
                    });
                }
                let dst = Self::expect_dst_reg(inst)?.to_string();
                let op_a = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("prmt missing operand a at line {}", inst.line),
                    })?;
                let op_b = inst
                    .operands
                    .get(2)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("prmt missing operand b at line {}", inst.line),
                    })?;
                let op_c = inst
                    .operands
                    .get(3)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("prmt missing selector c at line {}", inst.line),
                    })?;
                let va = self.load_operand(op_a, ValClass::U32, inst.line)?;
                let vb = self.load_operand(op_b, ValClass::U32, inst.line)?;
                let vc = self.load_operand(op_c, ValClass::U32, inst.line)?;

                let c0 = self.const_u32(0);
                let c3 = self.const_u32(3);
                let c4 = self.const_u32(4);
                let c8 = self.const_u32(8);
                let c15 = self.const_u32(15);
                let c128 = self.const_u32(128);
                let c255 = self.const_u32(255);

                let mut acc = c0;
                for i in 0..4u32 {
                    let c_shr = if i == 0 {
                        vc
                    } else {
                        let sh = self.const_u32(i * 4);
                        let t = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_SHIFT_RIGHT_LOGICAL,
                            &[self.ty_u32, t, vc, sh],
                        );
                        t
                    };
                    let sel = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, sel, c_shr, c15],
                    );
                    let idx_bit2 = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, idx_bit2, sel, c4],
                    );
                    let from_b = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_INOT_EQUAL,
                        &[self.ty_bool, from_b, idx_bit2, c0],
                    );
                    let src_word = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SELECT,
                        &[self.ty_u32, src_word, from_b, vb, va],
                    );
                    let idx_low2 = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, idx_low2, sel, c3],
                    );
                    let byte_shift = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SHIFT_LEFT_LOGICAL,
                        &[self.ty_u32, byte_shift, idx_low2, c3],
                    );
                    let shifted_w = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[self.ty_u32, shifted_w, src_word, byte_shift],
                    );
                    let raw_byte = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, raw_byte, shifted_w, c255],
                    );
                    let sign_bit = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, sign_bit, sel, c8],
                    );
                    let is_sign = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_INOT_EQUAL,
                        &[self.ty_bool, is_sign, sign_bit, c0],
                    );
                    let neg_bit = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, neg_bit, raw_byte, c128],
                    );
                    let is_neg = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_INOT_EQUAL,
                        &[self.ty_bool, is_neg, neg_bit, c0],
                    );
                    let sign_fill = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SELECT,
                        &[self.ty_u32, sign_fill, is_neg, c255, c0],
                    );
                    let out_byte = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SELECT,
                        &[self.ty_u32, out_byte, is_sign, sign_fill, raw_byte],
                    );
                    let placed = if i == 0 {
                        out_byte
                    } else {
                        let sh = self.const_u32(i * 8);
                        let t = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_SHIFT_LEFT_LOGICAL,
                            &[self.ty_u32, t, out_byte, sh],
                        );
                        t
                    };
                    let next_acc = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_OR,
                        &[self.ty_u32, next_acc, acc, placed],
                    );
                    acc = next_acc;
                }
                self.store_reg(&dst, acc, ValClass::U32, inst.line)?;
            }
            other => {
                return Err(PtxError::UnsupportedInstruction {
                    line: inst.line,
                    opcode: other.to_string(),
                });
            }
        }
        Ok(())
    }

    fn finish(mut self, kernel: &KernelEntry) -> PtxResult<Vec<u32>> {
        let main_id = self.alloc_id();
        let entry_lbl = self.alloc_id();

        self.lower_range(&kernel.body, 0, kernel.body.len(), None)?;
        if !self.terminated {
            push_inst(&mut self.fn_body, OP_RETURN, &[]);
        }

        let id_bound = self.next_id;
        let mut out = Vec::with_capacity(
            32 + self.decorations.len()
                + self.types_and_globals.len()
                + self.constants.len()
                + self.fn_vars.len()
                + self.fn_body.len(),
        );

        // 1. SPIR-V 1.5 Header
        out.extend_from_slice(&[SPIRV_MAGIC, SPIRV_VERSION_1_5, SPIRV_GENERATOR, id_bound, 0]);

        // 2. Capabilities
        push_inst(&mut out, OP_CAPABILITY, &[CAP_SHADER]);
        push_inst(&mut out, OP_CAPABILITY, &[CAP_INT64]);
        if self.uses_f64 {
            push_inst(&mut out, OP_CAPABILITY, &[CAP_FLOAT64]);
        }
        if self.uses_16bit {
            push_inst(&mut out, OP_CAPABILITY, &[CAP_INT16]);
            push_inst(&mut out, OP_CAPABILITY, &[CAP_STORAGE_BUFFER_16BIT_ACCESS]);
        }
        if self.uses_8bit {
            push_inst(&mut out, OP_CAPABILITY, &[CAP_INT8]);
            push_inst(&mut out, OP_CAPABILITY, &[CAP_STORAGE_BUFFER_8BIT_ACCESS]);
        }
        push_inst(
            &mut out,
            OP_CAPABILITY,
            &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
        );
        if self.uses_subgroup {
            push_inst(&mut out, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
        }
        if self.uses_subgroup_ballot {
            push_inst(&mut out, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
        }
        if self.uses_subgroup_shuffle {
            push_inst(&mut out, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_SHUFFLE]);
        }

        // 2b. Extended Instruction Set Import ("GLSL.std.450\0")
        push_inst(
            &mut out,
            OP_EXT_INST_IMPORT,
            &[
                self.glsl_ext_id,
                u32::from_le_bytes(*b"GLSL"),
                u32::from_le_bytes(*b".std"),
                u32::from_le_bytes(*b".450"),
                0x0000_0000,
            ],
        );

        // 3. Memory Model
        push_inst(
            &mut out,
            OP_MEMORY_MODEL,
            &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64, MEM_MODEL_GLSL450],
        );

        // 4. Entry Point ("main") listing ALL statically referenced global interface OpVariables (SPIR-V 1.4/1.5)
        let mut ep_ops = vec![
            EXEC_MODEL_GLCOMPUTE,
            main_id,
            u32::from_le_bytes(*b"main"),
            0x0000_0000,
            self.var_lid,
            self.var_wgid,
            self.var_nwg,
        ];
        if let Some(vpc) = self.var_pc {
            ep_ops.push(vpc);
        }
        if let Some(vlds) = self.var_lds {
            ep_ops.push(vlds);
        }
        if let Some(vsgid) = self.var_subgroup_lid {
            ep_ops.push(vsgid);
        }
        push_inst(&mut out, OP_ENTRY_POINT, &ep_ops);

        // 5. Execution Mode LocalSize
        push_inst(
            &mut out,
            OP_EXECUTION_MODE,
            &[
                main_id,
                EXEC_MODE_LOCAL_SIZE,
                self.block_dim[0],
                self.block_dim[1],
                self.block_dim[2],
            ],
        );

        // 6. Decorations
        out.extend_from_slice(&self.decorations);

        // 7. Types, Constants, Global Variables
        // Note: `types_and_globals` declares types before globals; `constants` uses scalar types
        // declared inside `types_and_globals`, so placing `constants` right after `types_and_globals`
        // satisfies strict SPIR-V def-before-use ordering!
        out.extend_from_slice(&self.types_and_globals);
        out.extend_from_slice(&self.constants);

        // 8. Function Definition
        push_inst(
            &mut out,
            OP_FUNCTION,
            &[self.ty_void, main_id, 0, self.ty_fn],
        );
        push_inst(&mut out, OP_LABEL, &[entry_lbl]);
        out.extend_from_slice(&self.fn_vars);
        out.extend_from_slice(&self.fn_body);
        push_inst(&mut out, OP_FUNCTION_END, &[]);

        Ok(out)
    }
}

/// Lowers a parsed PTX `KernelEntry` into a Khronos SPIR-V 1.5 compute shader
/// binary specialized for `block_dim`.
pub fn lower_kernel_to_spirv(
    kernel: &KernelEntry,
    block_dim: [u32; 3],
) -> PtxResult<CompiledSpirvKernel> {
    let (builder, params, push_constant_size) = SpirvBuilder::new(kernel, block_dim)?;
    let shared_memory_bytes = builder.total_shared_bytes;
    let words = builder.finish(kernel)?;
    Ok(CompiledSpirvKernel {
        name: kernel.name.clone(),
        block_dim,
        push_constant_size,
        params,
        shared_memory_bytes,
        words,
    })
}

/// Convenience helper: parses PTX source, finds `kernel_name`, and compiles it to SPIR-V 1.5.
pub fn compile_ptx_kernel_to_spirv(
    source: &str,
    kernel_name: &str,
    block_dim: [u32; 3],
) -> PtxResult<CompiledSpirvKernel> {
    let module = parse_ptx(source)?;
    let kernel = module
        .kernels
        .iter()
        .find(|k| k.name == kernel_name)
        .ok_or_else(|| PtxError::SemanticError {
            msg: format!("kernel `{kernel_name}` not found in PTX module"),
        })?;
    lower_kernel_to_spirv(kernel, block_dim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn fixture(name: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/cuda-api")
            .join(name);
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    #[test]
    fn compiles_all_seven_ptx_kernels_to_valid_spirv_1_5() {
        let cases = [
            ("vector_add_i32.ptx", "vector_add_i32", [64, 1, 1], 28, 0),
            ("vector_sub_i32.ptx", "vector_sub_i32", [64, 1, 1], 28, 0),
            ("vector_mul_i32.ptx", "vector_mul_i32", [64, 1, 1], 28, 0),
            ("vector_add_f32.ptx", "vector_add_f32", [64, 1, 1], 28, 0),
            ("matmul_i32.ptx", "matmul_i32", [8, 8, 1], 28, 0),
            (
                "shared_reverse_i32.ptx",
                "shared_reverse_i32",
                [64, 1, 1],
                20,
                256,
            ),
            ("reduce_sum_i32.ptx", "reduce_sum_i32", [64, 1, 1], 20, 256),
        ];

        for (file, name, block_dim, expected_pc, expected_lds) in cases {
            let src = fixture(file);
            let spv = compile_ptx_kernel_to_spirv(&src, name, block_dim)
                .unwrap_or_else(|e| panic!("SPIR-V codegen failed for {name}: {e}"));
            assert_eq!(spv.words[0], SPIRV_MAGIC);
            assert_eq!(spv.words[1], SPIRV_VERSION_1_5);
            assert!(spv.words[3] > 20, "{name} should allocate SPIR-V SSA IDs");
            assert_eq!(
                spv.push_constant_size, expected_pc,
                "{name} push constant size"
            );
            assert_eq!(
                spv.shared_memory_bytes, expected_lds,
                "{name} shared memory size"
            );

            // Walk SPIR-V instruction stream to verify structural framing (every word accounted for).
            let mut idx = 5usize;
            let mut saw_func_end = false;
            while idx < spv.words.len() {
                let w = spv.words[idx];
                let count = (w >> 16) as usize;
                let opcode = (w & 0xFFFF) as u16;
                assert!(
                    count >= 1,
                    "{name}: zero-length SPIR-V instruction at word {idx}"
                );
                assert!(
                    idx + count <= spv.words.len(),
                    "{name}: truncated SPIR-V instruction at word {idx}"
                );
                if opcode == OP_FUNCTION_END {
                    saw_func_end = true;
                }
                idx += count;
            }
            assert_eq!(idx, spv.words.len());
            assert!(saw_func_end, "{name}: missing OpFunctionEnd");
        }
    }
}
