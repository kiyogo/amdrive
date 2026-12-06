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
//! - Structurizes reducible CFGs natively (`OpLoopMerge` / `OpSelectionMerge`)
//!   and uses an `OpSwitch` state-machine fallback only for genuinely irreducible
//!   multi-entry CFGs; rejects unsupported warp-32 ops honestly.

use crate::ast::{GlobalSpace, Instruction, KernelEntry, Operand, PtxModule, PtxType, Statement};
use crate::cfg::{ControlFlowGraph, Terminator};
use crate::error::{PtxError, PtxResult};
use crate::parser::parse_ptx;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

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
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_SPEC_CONSTANT: u16 = 50;
const OP_FUNORD_EQUAL: u16 = 181;
const OP_FUNORD_NOT_EQUAL: u16 = 183;
const OP_FUNORD_LESS_THAN: u16 = 185;
const OP_FUNORD_GREATER_THAN: u16 = 187;
const OP_FUNORD_LESS_THAN_EQUAL: u16 = 189;
const OP_FUNORD_GREATER_THAN_EQUAL: u16 = 191;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_ATOMIC_AND: u16 = 241;
const OP_ATOMIC_OR: u16 = 242;
const OP_ATOMIC_XOR: u16 = 243;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;

// GLSL.std.450 extended instruction IDs
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_SABS: u32 = 5;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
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
const DEC_SPEC_ID: u32 = 1;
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

/// Kernel argument ABI in `CompiledSpirvKernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgAbi {
    PushConstant,
    StorageBuffer,
}

/// Packed module-scope initialized `.global` / `.const` buffer layout.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ModuleGlobalLayout {
    pub total_bytes: u32,
    pub offsets: BTreeMap<String, u32>,
    pub init_data: Vec<u8>,
}

/// Packs all non-shared `.global`/`.const` variables from a `PtxModule` into one
/// contiguous VRAM buffer image honoring alignment and little-endian initialization.
pub fn pack_module_globals(module: &PtxModule) -> ModuleGlobalLayout {
    let mut cursor = 0u32;
    let mut offsets = BTreeMap::new();
    let mut init_data = Vec::new();
    for g in &module.globals {
        if g.is_extern || g.space == GlobalSpace::Shared {
            continue;
        }
        let align = g.align.max(1);
        cursor = (cursor + align - 1) & !(align - 1);
        offsets.insert(g.name.clone(), cursor);
        init_data.resize(cursor as usize, 0);
        init_data.extend_from_slice(&g.init_bytes);
        if g.init_bytes.len() < g.byte_size as usize {
            init_data.resize(cursor as usize + g.byte_size as usize, 0);
        }
        cursor = cursor.saturating_add(g.byte_size);
    }
    let total_bytes = (cursor + 3) & !3;
    init_data.resize(total_bytes as usize, 0);
    ModuleGlobalLayout {
        total_bytes,
        offsets,
        init_data,
    }
}

/// Push-constant or arg-buffer layout entry for a single CUDA kernel parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvParamField {
    pub name: String,
    pub ty: PtxType,
    pub offset: u32,
    pub size: u32,
    /// Sorted byte sub-offsets within this parameter loaded as 64-bit non-float values
    /// (`ld.param.{u64,s64,b64}` / `.v2` / `.v4`), or conservatively every 8-byte aligned
    /// slot if the parameter's address is taken.
    pub ptr_suboffsets: Vec<u32>,
    /// True when `ptr_suboffsets` was populated conservatively (address-taken aggregate).
    pub ptr_suboffsets_conservative: bool,
    /// True for by-value aggregate/array parameters (`.param .b8 s[N]`), false for scalar params.
    pub is_aggregate: bool,
}

/// Compiled SPIR-V 1.5 compute shader module + PushConstant/StorageBuffer ABI layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledSpirvKernel {
    pub name: String,
    pub block_dim: [u32; 3],
    pub push_constant_size: u32,
    pub params: Vec<SpirvParamField>,
    pub shared_memory_bytes: u32,
    pub words: Vec<u32>,
    pub arg_abi: ArgAbi,
    pub arg_buffer_size: u32,
    pub arg_buf_ptr_offset: Option<u32>,
    pub global_ptr_offset: Option<u32>,
    pub global_data_size: u32,
    pub global_init_data: Vec<u8>,
    pub has_dynamic_shared: bool,
    pub dynamic_shared_spec_id: Option<u32>,
    pub static_shared_bytes: u32,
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

    // Shared memory (Workgroup array of u32, static + optional dynamic tail)
    var_lds: Option<u32>,
    ptr_wg_u32: Option<u32>,
    shared_byte_offsets: BTreeMap<String, u32>,
    dyn_shared_names: BTreeSet<String>,
    dyn_shared_base_byte: u32,
    has_dynamic_shared: bool,
    dynamic_shared_spec_id: Option<u32>,
    static_shared_bytes: u32,
    total_shared_bytes: u32,
    bar_red_byte_offset: Option<u32>,

    // Local memory (Function-scope array of u32, including body-local .param)
    var_local: Option<u32>,
    local_byte_offsets: BTreeMap<String, u32>,
    total_local_bytes: u32,

    // Module global data buffer (PhysicalStorageBuffer64) + ArgAbi::StorageBuffer
    arg_abi: ArgAbi,
    arg_buffer_size: u32,
    arg_buf_ptr_offset: Option<u32>,
    arg_buf_ptr_member: Option<u32>,
    global_ptr_offset: Option<u32>,
    global_ptr_member: Option<u32>,
    module_global_offsets: BTreeMap<String, u32>,
    param_byte_offsets: BTreeMap<String, u32>,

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
    terminated: bool,
}

fn operand_mentions_sym(op: &Operand, name: &str) -> bool {
    match op {
        Operand::Symbol(s) => s == name,
        Operand::Address { base, .. } => base == name,
        Operand::Vector(elems) => elems.iter().any(|e| operand_mentions_sym(e, name)),
        Operand::NegPred(inner) => operand_mentions_sym(inner, name),
        _ => false,
    }
}

fn stmt_mentions_sym(stmt: &Statement, name: &str) -> bool {
    match stmt {
        Statement::Inst(inst) => inst
            .operands
            .iter()
            .any(|op| operand_mentions_sym(op, name)),
        Statement::Call(c) => c.args.iter().any(|op| operand_mentions_sym(op, name)),
        _ => false,
    }
}

impl SpirvBuilder {
    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn new(
        module_opt: Option<&PtxModule>,
        global_layout: &ModuleGlobalLayout,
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
                Statement::ParamDecl(pd) => pd.ty == PtxType::F64,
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
                Statement::ParamDecl(pd) => is_16(pd.ty),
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
                Statement::ParamDecl(pd) => is_8(pd.ty),
                Statement::Inst(inst) => inst
                    .modifiers
                    .iter()
                    .any(|m| matches!(m.as_str(), ".u8" | ".s8" | ".b8")),
                Statement::Label(_) | Statement::Call(_) => false,
            });

        // Analyze parameter ABI requirements, global buffer usage, and shared memory usage.
        let param_names: BTreeSet<String> = kernel.params.iter().map(|p| p.name.clone()).collect();
        let mut addr_taken_params = BTreeSet::new();
        let mut param_u64_loads: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
        let mut uses_bar_red = false;
        let mut uses_reg_indirect_param = false;
        for stmt in &kernel.body {
            if let Statement::Inst(inst) = stmt {
                if inst.opcode == "bar" && inst.modifiers.iter().any(|m| m == ".red") {
                    uses_bar_red = true;
                }
                for op in &inst.operands {
                    for pname in &param_names {
                        if match op {
                            Operand::Symbol(s) => s == pname,
                            Operand::Vector(elems) => {
                                elems.iter().any(|e| operand_mentions_sym(e, pname))
                            }
                            _ => false,
                        } {
                            addr_taken_params.insert(pname.clone());
                        }
                    }
                }
                if inst.opcode == "ld"
                    && inst.modifiers.iter().any(|m| m == ".param")
                    && let Some(Operand::Address { base, offset }) = inst.operands.get(1)
                {
                    if base.starts_with('%')
                        || *offset != 0
                        || matches!(inst.operands.first(), Some(Operand::Vector(_)))
                    {
                        uses_reg_indirect_param = true;
                    }
                    let is_64bit_nonfloat = inst
                        .modifiers
                        .iter()
                        .any(|m| matches!(m.as_str(), ".u64" | ".s64" | ".b64"));
                    if is_64bit_nonfloat && param_names.contains(base) {
                        let lanes: i64 = if inst.modifiers.iter().any(|m| m == ".v4") {
                            4
                        } else if inst.modifiers.iter().any(|m| m == ".v2") {
                            2
                        } else if let Some(Operand::Vector(v)) = inst.operands.first() {
                            v.len().max(1) as i64
                        } else {
                            1
                        };
                        let entry = param_u64_loads.entry(base.clone()).or_default();
                        for lane in 0..lanes {
                            let sub = *offset + lane * 8;
                            if sub >= 0 {
                                entry.insert(sub as u32);
                            }
                        }
                    }
                }
            }
        }

        let needs_global_ptr = global_layout.total_bytes > 0
            && global_layout
                .offsets
                .keys()
                .any(|gname| kernel.body.iter().any(|s| stmt_mentions_sym(s, gname)));

        let mut param_fields = Vec::with_capacity(kernel.params.len());
        let mut param_byte_offsets = BTreeMap::new();
        let mut cursor = 0u32;
        for p in &kernel.params {
            let (align, sz) = if p.ty == PtxType::Pred && p.array_len.is_none() {
                (4u32, 4u32)
            } else {
                (p.effective_align(), p.total_bytes().max(1))
            };
            cursor = (cursor + align - 1) & !(align - 1);
            let is_aggregate = p.array_len.is_some();
            let conservative = addr_taken_params.contains(&p.name) && sz >= 8;
            let ptr_suboffsets: Vec<u32> = if conservative {
                (0..sz)
                    .step_by(8)
                    .filter(|&sub| sub.saturating_add(8) <= sz)
                    .collect()
            } else if let Some(set) = param_u64_loads.get(&p.name) {
                set.iter()
                    .copied()
                    .filter(|&sub| sub.saturating_add(8) <= sz)
                    .collect()
            } else {
                Vec::new()
            };
            param_fields.push(SpirvParamField {
                name: p.name.clone(),
                ty: p.ty,
                offset: cursor,
                size: sz,
                ptr_suboffsets,
                ptr_suboffsets_conservative: conservative,
                is_aggregate,
            });
            param_byte_offsets.insert(p.name.clone(), cursor);
            cursor += sz;
        }
        let raw_params_end = cursor;
        let has_subword_or_array = param_fields.iter().zip(kernel.params.iter()).any(|(f, p)| {
            p.array_len.is_some() || f.size < 4 || f.offset % 4 != 0 || f.size % 4 != 0
        });
        let pc_limit = if needs_global_ptr { 120 } else { 128 };
        let arg_abi = if !addr_taken_params.is_empty()
            || uses_reg_indirect_param
            || has_subword_or_array
            || raw_params_end > pc_limit
        {
            ArgAbi::StorageBuffer
        } else {
            ArgAbi::PushConstant
        };
        let arg_buffer_size = if arg_abi == ArgAbi::StorageBuffer {
            (raw_params_end + 3) & !3
        } else {
            0
        };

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
            dyn_shared_names: BTreeSet::new(),
            dyn_shared_base_byte: 0,
            has_dynamic_shared: false,
            dynamic_shared_spec_id: None,
            static_shared_bytes: 0,
            total_shared_bytes: 0,
            bar_red_byte_offset: None,
            var_local: None,
            local_byte_offsets: BTreeMap::new(),
            total_local_bytes: 0,
            arg_abi,
            arg_buffer_size,
            arg_buf_ptr_offset: None,
            arg_buf_ptr_member: None,
            global_ptr_offset: None,
            global_ptr_member: None,
            module_global_offsets: global_layout.offsets.clone(),
            param_byte_offsets,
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

        // 5. PushConstant / StorageBuffer parameter block (+ optional global_base_ptr)
        let mut pc_member_types = Vec::new();
        let mut pc_member_offsets = Vec::new();
        let pc_size: u32 = if arg_abi == ArgAbi::PushConstant {
            let mut end_off = 0u32;
            for (idx, pf) in param_fields.iter().enumerate() {
                let vc = ValClass::from_ptx(pf.ty)?;
                b.param_info.insert(pf.name.clone(), (idx as u32, pf.ty));
                pc_member_types.push(b.spirv_type(vc));
                pc_member_offsets.push(pf.offset);
                end_off = pf.offset + pf.size;
            }
            if needs_global_ptr {
                let g_off = (end_off + 7) & !7;
                b.global_ptr_member = Some(pc_member_types.len() as u32);
                b.global_ptr_offset = Some(g_off);
                pc_member_types.push(b.ty_u64);
                pc_member_offsets.push(g_off);
                end_off = g_off + 8;
            }
            (end_off + 3) & !3
        } else {
            for (idx, pf) in param_fields.iter().enumerate() {
                b.param_info.insert(pf.name.clone(), (idx as u32, pf.ty));
            }
            b.arg_buf_ptr_member = Some(0);
            b.arg_buf_ptr_offset = Some(0);
            pc_member_types.push(b.ty_u64);
            pc_member_offsets.push(0);
            let mut end_off = 8u32;
            if needs_global_ptr {
                b.global_ptr_member = Some(1);
                b.global_ptr_offset = Some(8);
                pc_member_types.push(b.ty_u64);
                pc_member_offsets.push(8);
                end_off = 16;
            }
            end_off
        };

        if !pc_member_types.is_empty() {
            let st = b.alloc_id();
            let mut ops = Vec::with_capacity(1 + pc_member_types.len());
            ops.push(st);
            ops.extend_from_slice(&pc_member_types);
            push_inst(&mut b.types_and_globals, OP_TYPE_STRUCT, &ops);
            push_inst(&mut b.decorations, OP_DECORATE, &[st, DEC_BLOCK]);
            for (idx, &off) in pc_member_offsets.iter().enumerate() {
                push_inst(
                    &mut b.decorations,
                    OP_MEMBER_DECORATE,
                    &[st, idx as u32, DEC_OFFSET, off],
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

        // 6. Collect static .shared (kernel + module) and dynamic .extern .shared -> single Workgroup u32[] array
        let mut shared_cursor = 0u32;
        if let Some(m) = module_opt {
            for g in &m.globals {
                if g.space == GlobalSpace::Shared {
                    if g.is_extern {
                        if kernel.body.iter().any(|s| stmt_mentions_sym(s, &g.name)) {
                            b.dyn_shared_names.insert(g.name.clone());
                        }
                    } else if kernel.body.iter().any(|s| stmt_mentions_sym(s, &g.name)) {
                        let align = g.align.max(4);
                        shared_cursor = (shared_cursor + align - 1) & !(align - 1);
                        b.shared_byte_offsets.insert(g.name.clone(), shared_cursor);
                        shared_cursor = shared_cursor.saturating_add(g.byte_size);
                    }
                }
            }
        }
        for stmt in &kernel.body {
            if let Statement::SharedDecl(sd) = stmt {
                let align = sd.align.max(4);
                shared_cursor = (shared_cursor + align - 1) & !(align - 1);
                b.shared_byte_offsets.insert(sd.name.clone(), shared_cursor);
                shared_cursor = shared_cursor.saturating_add(sd.total_bytes());
            }
        }
        if uses_bar_red {
            shared_cursor = (shared_cursor + 3) & !3;
            b.bar_red_byte_offset = Some(shared_cursor);
            shared_cursor = shared_cursor.saturating_add(4);
        }
        b.static_shared_bytes = shared_cursor;
        b.total_shared_bytes = shared_cursor;
        if !b.dyn_shared_names.is_empty() {
            b.has_dynamic_shared = true;
            b.dynamic_shared_spec_id = Some(0);
            b.dyn_shared_base_byte = (shared_cursor + 15) & !15;
            for dname in b.dyn_shared_names.clone() {
                b.shared_byte_offsets.insert(dname, b.dyn_shared_base_byte);
            }
        }
        if b.total_shared_bytes > 65_536 {
            return Err(PtxError::SemanticError {
                msg: format!(
                    "shared memory ({} bytes) exceeds 64 KiB Polaris LDS limit",
                    b.total_shared_bytes
                ),
            });
        }
        if b.total_shared_bytes > 0 || b.has_dynamic_shared {
            let lds_dwords = if b.has_dynamic_shared {
                b.dyn_shared_base_byte.div_ceil(4).max(1)
            } else {
                b.total_shared_bytes.div_ceil(4)
            };
            let len_id = b.alloc_id();
            let ty_arr = b.alloc_id();
            if b.has_dynamic_shared {
                push_inst(&mut b.decorations, OP_DECORATE, &[len_id, DEC_SPEC_ID, 0]);
                push_inst(
                    &mut b.types_and_globals,
                    OP_SPEC_CONSTANT,
                    &[b.ty_u32, len_id, lds_dwords],
                );
            } else {
                push_inst(
                    &mut b.types_and_globals,
                    OP_CONSTANT,
                    &[b.ty_u32, len_id, lds_dwords],
                );
            }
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

        // 6b. Collect .local and body-local .param declarations -> single Function-scope u32[] array
        let mut local_cursor = 0u32;
        for stmt in &kernel.body {
            match stmt {
                Statement::LocalDecl(ld) => {
                    let align = ld.align.max(4);
                    local_cursor = (local_cursor + align - 1) & !(align - 1);
                    b.local_byte_offsets.insert(ld.name.clone(), local_cursor);
                    local_cursor = local_cursor.saturating_add(ld.total_bytes());
                }
                Statement::ParamDecl(pd) => {
                    let align = pd.align.max(4);
                    local_cursor = (local_cursor + align - 1) & !(align - 1);
                    b.local_byte_offsets.insert(pd.name.clone(), local_cursor);
                    local_cursor = local_cursor.saturating_add(pd.total_bytes());
                }
                _ => {}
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

        // 7. Collect register declarations (Function-scope OpVariables)
        for stmt in &kernel.body {
            if let Statement::RegDecl(decl) = stmt {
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

    fn load_pc_member_u64(&mut self, member_idx: u32) -> PtxResult<u32> {
        let var_pc = self.var_pc.ok_or_else(|| PtxError::SemanticError {
            msg: "internal missing push constant variable for pointer load".to_string(),
        })?;
        let ptr_pc_u64 = self.ptr_pc_u64.ok_or_else(|| PtxError::SemanticError {
            msg: "internal missing push constant u64 pointer type".to_string(),
        })?;
        let idx = self.const_u32(member_idx);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_ACCESS_CHAIN,
            &[ptr_pc_u64, ptr, var_pc, idx],
        );
        let val = self.alloc_id();
        push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u64, val, ptr]);
        Ok(val)
    }

    fn convert_value(
        &mut self,
        val_id: u32,
        from: ValClass,
        to: ValClass,
        line: usize,
    ) -> PtxResult<u32> {
        self.convert_value_signed(val_id, from, to, false, line)
    }

    fn convert_value_signed(
        &mut self,
        val_id: u32,
        from: ValClass,
        to: ValClass,
        signed: bool,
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
        if from == ValClass::U32 && to == ValClass::U64 {
            let res = self.alloc_id();
            let op = if signed { OP_SCONVERT } else { OP_UCONVERT };
            push_inst(&mut self.fn_body, op, &[self.ty_u64, res, val_id]);
            return Ok(res);
        }
        if from == ValClass::U64 && to == ValClass::U32 {
            let res = self.alloc_id();
            push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u32, res, val_id]);
            return Ok(res);
        }
        Err(PtxError::SemanticError {
            msg: format!("incompatible SPIR-V value conversion {from:?} -> {to:?} at line {line}"),
        })
    }

    fn normalize_sub32(&mut self, val32: u32, ty: PtxType) -> u32 {
        match ty {
            PtxType::U8 | PtxType::B8 => {
                let mask = self.const_u32(0xFF);
                let r = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, r, val32, mask],
                );
                r
            }
            PtxType::S8 => {
                let c24 = self.const_u32(24);
                let shl = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.ty_u32, shl, val32, c24],
                );
                let res = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_RIGHT_ARITHMETIC,
                    &[self.ty_u32, res, shl, c24],
                );
                res
            }
            PtxType::U16 | PtxType::B16 | PtxType::F16 => {
                let mask = self.const_u32(0xFFFF);
                let r = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_AND,
                    &[self.ty_u32, r, val32, mask],
                );
                r
            }
            PtxType::S16 => {
                let c16 = self.const_u32(16);
                let shl = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.ty_u32, shl, val32, c16],
                );
                let res = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_RIGHT_ARITHMETIC,
                    &[self.ty_u32, res, shl, c16],
                );
                res
            }
            _ => val32,
        }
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
        self.convert_value_signed(raw, rvc, expected, rty.is_signed_int(), line)
    }

    fn store_reg(
        &mut self,
        reg: &str,
        val_id: u32,
        val_vc: ValClass,
        line: usize,
    ) -> PtxResult<()> {
        self.store_reg_typed(reg, val_id, val_vc, false, line)
    }

    fn store_reg_typed(
        &mut self,
        reg: &str,
        val_id: u32,
        val_vc: ValClass,
        src_signed: bool,
        line: usize,
    ) -> PtxResult<()> {
        let &(var_id, rty) = self
            .reg_vars
            .get(reg)
            .ok_or_else(|| PtxError::SemanticError {
                msg: format!("use of undeclared PTX register `{reg}` at line {line}"),
            })?;
        let rvc = ValClass::from_ptx(rty)?;
        let conv = self.convert_value_signed(val_id, val_vc, rvc, src_signed, line)?;
        push_inst(&mut self.fn_body, OP_STORE, &[var_id, conv]);
        Ok(())
    }

    fn load_special_reg(&mut self, sr: &str, line: usize) -> PtxResult<(u32, ValClass)> {
        if sr == "%globaltimer" {
            return Ok((self.const_u64(0), ValClass::U64));
        }
        if sr.starts_with("%envreg") {
            return Ok((self.const_u32(0), ValClass::U32));
        }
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
            "%ntid.x" => return Ok((self.const_u32(self.block_dim[0]), ValClass::U32)),
            "%ntid.y" => return Ok((self.const_u32(self.block_dim[1]), ValClass::U32)),
            "%ntid.z" => return Ok((self.const_u32(self.block_dim[2]), ValClass::U32)),
            "%laneid" => return Ok((self.emit_warp32_lane_partition().0, ValClass::U32)),
            "%lanemask_eq" => {
                let (lane32, _, _) = self.emit_warp32_lane_partition();
                let one = self.const_u32(1);
                let eq = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.ty_u32, eq, one, lane32],
                );
                return Ok((eq, ValClass::U32));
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
                return Ok((lt, ValClass::U32));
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
                return Ok((le, ValClass::U32));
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
                return Ok((gt, ValClass::U32));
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
                return Ok((ge, ValClass::U32));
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
        Ok((val, ValClass::U32))
    }

    fn load_operand(&mut self, op: &Operand, expected: ValClass, line: usize) -> PtxResult<u32> {
        match op {
            Operand::Reg(r) => self.load_reg(r, expected, line),
            Operand::SpecialReg(sr) => {
                let (v, src_vc) = self.load_special_reg(sr, line)?;
                self.convert_value(v, src_vc, expected, line)
            }
            Operand::Symbol(sym) => {
                if let Some(&byte_off) = self.shared_byte_offsets.get(sym) {
                    match expected {
                        ValClass::U32 => Ok(self.const_u32(byte_off)),
                        ValClass::U64 => Ok(self.const_u64(u64::from(byte_off))),
                        _ => Err(PtxError::SemanticError {
                            msg: format!(
                                "invalid shared address target type {expected:?} at line {line}"
                            ),
                        }),
                    }
                } else if let Some(&byte_off) = self.local_byte_offsets.get(sym) {
                    match expected {
                        ValClass::U32 => Ok(self.const_u32(byte_off)),
                        ValClass::U64 => Ok(self.const_u64(u64::from(byte_off))),
                        _ => Err(PtxError::SemanticError {
                            msg: format!(
                                "invalid local address target type {expected:?} at line {line}"
                            ),
                        }),
                    }
                } else if let Some(&byte_off) = self.module_global_offsets.get(sym) {
                    let m = self.global_ptr_member.ok_or_else(|| PtxError::SemanticError {
                        msg: format!(
                            "global symbol `{sym}` referenced without global_base_ptr at line {line}"
                        ),
                    })?;
                    let base64 = self.load_pc_member_u64(m)?;
                    let addr64 = if byte_off != 0 {
                        let off_c = self.const_u64(u64::from(byte_off));
                        let s = self.alloc_id();
                        push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u64, s, base64, off_c]);
                        s
                    } else {
                        base64
                    };
                    self.convert_value(addr64, ValClass::U64, expected, line)
                } else if let Some(&p_off) = self.param_byte_offsets.get(sym)
                    && let Some(m) = self.arg_buf_ptr_member
                {
                    let base64 = self.load_pc_member_u64(m)?;
                    let addr64 = if p_off != 0 {
                        let off_c = self.const_u64(u64::from(p_off));
                        let s = self.alloc_id();
                        push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u64, s, base64, off_c]);
                        s
                    } else {
                        base64
                    };
                    self.convert_value(addr64, ValClass::U64, expected, line)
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
                ValClass::U32 => Ok(self.const_u32((*v as f32).to_bits())),
                ValClass::U64 => Ok(self.const_u64(v.to_bits())),
                ValClass::Bool => Ok(self.const_bool(*v != 0.0)),
            },
            other => Err(PtxError::SemanticError {
                msg: format!("unexpected value operand {other:?} at line {line}"),
            }),
        }
    }

    fn load_vector_packed(
        &mut self,
        elems: &[Operand],
        target_vc: ValClass,
        total_bits: u32,
        line: usize,
    ) -> PtxResult<u32> {
        let k = elems.len() as u32;
        if k == 0 || !total_bits.is_multiple_of(k) {
            return Err(PtxError::SemanticError {
                msg: format!(
                    "vector pack element count {k} incompatible with {total_bits}-bit target at line {line}"
                ),
            });
        }
        let elem_bits = total_bits / k;
        if total_bits == 32 {
            let mask_val = if elem_bits < 32 {
                Some((1u32 << elem_bits) - 1)
            } else {
                None
            };
            let mut acc = self.const_u32(0);
            for (idx, elem) in elems.iter().enumerate() {
                let raw = match elem {
                    Operand::IntLit(v) => self.const_u32(*v as u32),
                    Operand::FloatLit(fv) => self.const_u32((*fv as f32).to_bits()),
                    _ => self.load_operand(elem, ValClass::U32, line)?,
                };
                let masked = if let Some(m) = mask_val {
                    let mc = self.const_u32(m);
                    let t = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, t, raw, mc],
                    );
                    t
                } else {
                    raw
                };
                let placed = if idx > 0 {
                    let sh = self.const_u32((idx as u32) * elem_bits);
                    let t = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SHIFT_LEFT_LOGICAL,
                        &[self.ty_u32, t, masked, sh],
                    );
                    t
                } else {
                    masked
                };
                let next_acc = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_OR,
                    &[self.ty_u32, next_acc, acc, placed],
                );
                acc = next_acc;
            }
            self.convert_value(acc, ValClass::U32, target_vc, line)
        } else if total_bits == 64 {
            let mask_val = if elem_bits < 32 {
                Some((1u32 << elem_bits) - 1)
            } else {
                None
            };
            let mut acc = self.const_u64(0);
            for (idx, elem) in elems.iter().enumerate() {
                let raw32 = match elem {
                    Operand::IntLit(v) => self.const_u32(*v as u32),
                    Operand::FloatLit(fv) => self.const_u32((*fv as f32).to_bits()),
                    _ => self.load_operand(elem, ValClass::U32, line)?,
                };
                let masked = if let Some(m) = mask_val {
                    let mc = self.const_u32(m);
                    let t = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, t, raw32, mc],
                    );
                    t
                } else {
                    raw32
                };
                let wide = self.alloc_id();
                push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u64, wide, masked]);
                let placed = if idx > 0 {
                    let sh = self.const_u64(u64::from((idx as u32) * elem_bits));
                    let t = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SHIFT_LEFT_LOGICAL,
                        &[self.ty_u64, t, wide, sh],
                    );
                    t
                } else {
                    wide
                };
                let next_acc = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_BITWISE_OR,
                    &[self.ty_u64, next_acc, acc, placed],
                );
                acc = next_acc;
            }
            self.convert_value(acc, ValClass::U64, target_vc, line)
        } else {
            Err(PtxError::SemanticError {
                msg: format!("unsupported packed vector width {total_bits} at line {line}"),
            })
        }
    }

    fn resolve_shared_byte_off(&mut self, base: &str, offset: i64, line: usize) -> PtxResult<u32> {
        let byte_off32 = if let Some(&sym_off) = self.shared_byte_offsets.get(base) {
            self.const_u32(sym_off)
        } else {
            let &(_, rty) = self
                .reg_vars
                .get(base)
                .ok_or_else(|| PtxError::SemanticError {
                    msg: format!("unknown shared address base `{base}` at line {line}"),
                })?;
            if rty.bit_width() <= 64 {
                self.load_reg(base, ValClass::U32, line)?
            } else {
                return Err(PtxError::SemanticError {
                    msg: format!("invalid shared address register `{base}` at line {line}"),
                });
            }
        };
        if offset != 0 {
            let off_c = self.const_u32(offset as u32);
            let sum = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u32, sum, byte_off32, off_c],
            );
            Ok(sum)
        } else {
            Ok(byte_off32)
        }
    }

    fn shared_word_ptr_from_byte_off(&mut self, eff_byte: u32, line: usize) -> PtxResult<u32> {
        let Some(var_lds) = self.var_lds else {
            return Err(PtxError::SemanticError {
                msg: format!("shared memory access without .shared declaration at line {line}"),
            });
        };
        let ptr_wg_u32 = self.ptr_wg_u32.ok_or_else(|| PtxError::SemanticError {
            msg: "internal missing workgroup pointer type".to_string(),
        })?;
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

    fn resolve_shared_word_ptr(&mut self, base: &str, offset: i64, line: usize) -> PtxResult<u32> {
        let eff_byte = self.resolve_shared_byte_off(base, offset, line)?;
        self.shared_word_ptr_from_byte_off(eff_byte, line)
    }

    fn load_shared_typed(
        &mut self,
        base: &str,
        offset: i64,
        ty: PtxType,
        line: usize,
    ) -> PtxResult<(u32, ValClass)> {
        let eff_byte = self.resolve_shared_byte_off(base, offset, line)?;
        let bits = ty.bit_width();
        if bits == 64 {
            let lo_ptr = self.shared_word_ptr_from_byte_off(eff_byte, line)?;
            let c4 = self.const_u32(4);
            let eff_hi = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u32, eff_hi, eff_byte, c4],
            );
            let hi_ptr = self.shared_word_ptr_from_byte_off(eff_hi, line)?;
            let lo32 = self.alloc_id();
            let hi32 = self.alloc_id();
            push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, lo32, lo_ptr]);
            push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, hi32, hi_ptr]);
            let lo64 = self.alloc_id();
            let hi64 = self.alloc_id();
            push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u64, lo64, lo32]);
            push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u64, hi64, hi32]);
            let c32 = self.const_u64(32);
            let hi_sh = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_SHIFT_LEFT_LOGICAL,
                &[self.ty_u64, hi_sh, hi64, c32],
            );
            let combined = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_BITWISE_OR,
                &[self.ty_u64, combined, hi_sh, lo64],
            );
            let target_vc = ValClass::from_ptx(ty)?;
            let out = self.convert_value(combined, ValClass::U64, target_vc, line)?;
            return Ok((out, target_vc));
        }
        let word_ptr = self.shared_word_ptr_from_byte_off(eff_byte, line)?;
        let raw_w = self.alloc_id();
        push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, raw_w, word_ptr]);
        if bits < 32 {
            let c3 = self.const_u32(3);
            let c_sh3 = self.const_u32(3);
            let byte_in_word = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_BITWISE_AND,
                &[self.ty_u32, byte_in_word, eff_byte, c3],
            );
            let bit_shift = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_SHIFT_LEFT_LOGICAL,
                &[self.ty_u32, bit_shift, byte_in_word, c_sh3],
            );
            let shifted = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.ty_u32, shifted, raw_w, bit_shift],
            );
            return Ok((self.normalize_sub32(shifted, ty), ValClass::U32));
        }
        let vc = ValClass::from_ptx(ty)?;
        let out = self.convert_value(raw_w, ValClass::U32, vc, line)?;
        Ok((out, vc))
    }

    fn store_shared_typed(
        &mut self,
        base: &str,
        offset: i64,
        ty: PtxType,
        val: u32,
        vc: ValClass,
        line: usize,
    ) -> PtxResult<()> {
        let eff_byte = self.resolve_shared_byte_off(base, offset, line)?;
        let bits = ty.bit_width();
        if bits == 64 {
            let val64 = self.convert_value(val, vc, ValClass::U64, line)?;
            let (lo32, hi32) = self.split_u64_to_u32(val64);
            let lo_ptr = self.shared_word_ptr_from_byte_off(eff_byte, line)?;
            let c4 = self.const_u32(4);
            let eff_hi = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u32, eff_hi, eff_byte, c4],
            );
            let hi_ptr = self.shared_word_ptr_from_byte_off(eff_hi, line)?;
            push_inst(&mut self.fn_body, OP_STORE, &[lo_ptr, lo32]);
            push_inst(&mut self.fn_body, OP_STORE, &[hi_ptr, hi32]);
            return Ok(());
        }
        let raw32 = self.convert_value(val, vc, ValClass::U32, line)?;
        let word_ptr = self.shared_word_ptr_from_byte_off(eff_byte, line)?;
        if bits == 32 {
            push_inst(&mut self.fn_body, OP_STORE, &[word_ptr, raw32]);
            return Ok(());
        }
        let field_mask_val = if bits == 8 { 0xFFu32 } else { 0xFFFFu32 };
        let c3 = self.const_u32(3);
        let c_sh3 = self.const_u32(3);
        let byte_in_word = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u32, byte_in_word, eff_byte, c3],
        );
        let bit_shift = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_LEFT_LOGICAL,
            &[self.ty_u32, bit_shift, byte_in_word, c_sh3],
        );
        let fmask_c = self.const_u32(field_mask_val);
        let val_masked = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u32, val_masked, raw32, fmask_c],
        );
        let val_shifted = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_LEFT_LOGICAL,
            &[self.ty_u32, val_shifted, val_masked, bit_shift],
        );
        let mask_shifted = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_LEFT_LOGICAL,
            &[self.ty_u32, mask_shifted, fmask_c, bit_shift],
        );
        let clear_mask = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_NOT,
            &[self.ty_u32, clear_mask, mask_shifted],
        );
        let scope_c = self.const_u32(SCOPE_WORKGROUP);
        let sem_c = self.const_u32(SEMANTICS_NONE);
        let d1 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_ATOMIC_AND,
            &[self.ty_u32, d1, word_ptr, scope_c, sem_c, clear_mask],
        );
        let d2 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_ATOMIC_OR,
            &[self.ty_u32, d2, word_ptr, scope_c, sem_c, val_shifted],
        );
        Ok(())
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

    fn resolve_local_byte_off(&mut self, base: &str, offset: i64, line: usize) -> PtxResult<u32> {
        let byte_off32 = if let Some(&sym_off) = self.local_byte_offsets.get(base) {
            self.const_u32(sym_off)
        } else {
            let &(_, rty) = self
                .reg_vars
                .get(base)
                .ok_or_else(|| PtxError::SemanticError {
                    msg: format!("unknown local address base `{base}` at line {line}"),
                })?;
            if rty.bit_width() <= 64 {
                self.load_reg(base, ValClass::U32, line)?
            } else {
                return Err(PtxError::SemanticError {
                    msg: format!("invalid local address register `{base}` at line {line}"),
                });
            }
        };
        if offset != 0 {
            let off_c = self.const_u32(offset as u32);
            let sum = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u32, sum, byte_off32, off_c],
            );
            Ok(sum)
        } else {
            Ok(byte_off32)
        }
    }

    fn local_word_ptr_from_byte_off(&mut self, eff_byte: u32, line: usize) -> PtxResult<u32> {
        let Some(var_local) = self.var_local else {
            return Err(PtxError::SemanticError {
                msg: format!("local memory access without .local declaration at line {line}"),
            });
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

    fn load_local_typed(
        &mut self,
        base: &str,
        offset: i64,
        ty: PtxType,
        line: usize,
    ) -> PtxResult<(u32, ValClass)> {
        let eff_byte = self.resolve_local_byte_off(base, offset, line)?;
        let bits = ty.bit_width();
        if bits == 64 {
            let lo_ptr = self.local_word_ptr_from_byte_off(eff_byte, line)?;
            let c4 = self.const_u32(4);
            let eff_hi = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u32, eff_hi, eff_byte, c4],
            );
            let hi_ptr = self.local_word_ptr_from_byte_off(eff_hi, line)?;
            let lo32 = self.alloc_id();
            let hi32 = self.alloc_id();
            push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, lo32, lo_ptr]);
            push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, hi32, hi_ptr]);
            let lo64 = self.alloc_id();
            let hi64 = self.alloc_id();
            push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u64, lo64, lo32]);
            push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u64, hi64, hi32]);
            let c32 = self.const_u64(32);
            let hi_sh = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_SHIFT_LEFT_LOGICAL,
                &[self.ty_u64, hi_sh, hi64, c32],
            );
            let combined = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_BITWISE_OR,
                &[self.ty_u64, combined, hi_sh, lo64],
            );
            let vc = ValClass::from_ptx(ty)?;
            let out = self.convert_value(combined, ValClass::U64, vc, line)?;
            return Ok((out, vc));
        }
        let word_ptr = self.local_word_ptr_from_byte_off(eff_byte, line)?;
        let raw_w = self.alloc_id();
        push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, raw_w, word_ptr]);
        if bits < 32 {
            let c3 = self.const_u32(3);
            let c_sh3 = self.const_u32(3);
            let byte_in_word = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_BITWISE_AND,
                &[self.ty_u32, byte_in_word, eff_byte, c3],
            );
            let bit_shift = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_SHIFT_LEFT_LOGICAL,
                &[self.ty_u32, bit_shift, byte_in_word, c_sh3],
            );
            let shifted = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.ty_u32, shifted, raw_w, bit_shift],
            );
            return Ok((self.normalize_sub32(shifted, ty), ValClass::U32));
        }
        let vc = ValClass::from_ptx(ty)?;
        let out = self.convert_value(raw_w, ValClass::U32, vc, line)?;
        Ok((out, vc))
    }

    fn store_local_typed(
        &mut self,
        base: &str,
        offset: i64,
        ty: PtxType,
        val: u32,
        vc: ValClass,
        line: usize,
    ) -> PtxResult<()> {
        let eff_byte = self.resolve_local_byte_off(base, offset, line)?;
        let bits = ty.bit_width();
        if bits == 64 {
            let val64 = self.convert_value(val, vc, ValClass::U64, line)?;
            let (lo32, hi32) = self.split_u64_to_u32(val64);
            let lo_ptr = self.local_word_ptr_from_byte_off(eff_byte, line)?;
            let c4 = self.const_u32(4);
            let eff_hi = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u32, eff_hi, eff_byte, c4],
            );
            let hi_ptr = self.local_word_ptr_from_byte_off(eff_hi, line)?;
            push_inst(&mut self.fn_body, OP_STORE, &[lo_ptr, lo32]);
            push_inst(&mut self.fn_body, OP_STORE, &[hi_ptr, hi32]);
            return Ok(());
        }
        let raw32 = self.convert_value(val, vc, ValClass::U32, line)?;
        let word_ptr = self.local_word_ptr_from_byte_off(eff_byte, line)?;
        if bits == 32 {
            push_inst(&mut self.fn_body, OP_STORE, &[word_ptr, raw32]);
            return Ok(());
        }
        let field_mask_val = if bits == 8 { 0xFFu32 } else { 0xFFFFu32 };
        let c3 = self.const_u32(3);
        let c_sh3 = self.const_u32(3);
        let byte_in_word = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u32, byte_in_word, eff_byte, c3],
        );
        let bit_shift = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_LEFT_LOGICAL,
            &[self.ty_u32, bit_shift, byte_in_word, c_sh3],
        );
        let fmask_c = self.const_u32(field_mask_val);
        let val_masked = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u32, val_masked, raw32, fmask_c],
        );
        let val_shifted = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_LEFT_LOGICAL,
            &[self.ty_u32, val_shifted, val_masked, bit_shift],
        );
        let mask_shifted = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_LEFT_LOGICAL,
            &[self.ty_u32, mask_shifted, fmask_c, bit_shift],
        );
        let clear_mask = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_NOT,
            &[self.ty_u32, clear_mask, mask_shifted],
        );
        let old_w = self.alloc_id();
        push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, old_w, word_ptr]);
        let cleared = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u32, cleared, old_w, clear_mask],
        );
        let new_w = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_OR,
            &[self.ty_u32, new_w, cleared, val_shifted],
        );
        push_inst(&mut self.fn_body, OP_STORE, &[word_ptr, new_w]);
        Ok(())
    }

    fn resolve_global_addr_64(&mut self, base: &str, offset: i64, line: usize) -> PtxResult<u32> {
        let base64 = if let Some(&sym_off) = self.module_global_offsets.get(base) {
            let m = self
                .global_ptr_member
                .ok_or_else(|| PtxError::SemanticError {
                    msg: format!(
                        "global symbol `{base}` accessed without global_base_ptr at line {line}"
                    ),
                })?;
            let gbase = self.load_pc_member_u64(m)?;
            if sym_off != 0 {
                let off_c = self.const_u64(u64::from(sym_off));
                let s = self.alloc_id();
                push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u64, s, gbase, off_c]);
                s
            } else {
                gbase
            }
        } else if let Some(&p_off) = self.param_byte_offsets.get(base)
            && let Some(m) = self.arg_buf_ptr_member
        {
            let abase = self.load_pc_member_u64(m)?;
            if p_off != 0 {
                let off_c = self.const_u64(u64::from(p_off));
                let s = self.alloc_id();
                push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u64, s, abase, off_c]);
                s
            } else {
                abase
            }
        } else {
            self.load_reg(base, ValClass::U64, line)?
        };
        if offset != 0 {
            let off_c = self.const_u64(offset as u64);
            let sum = self.alloc_id();
            push_inst(
                &mut self.fn_body,
                OP_IADD,
                &[self.ty_u64, sum, base64, off_c],
            );
            Ok(sum)
        } else {
            Ok(base64)
        }
    }

    fn psb_ptr_from_addr_64(
        &mut self,
        eff64: u32,
        vc: ValClass,
        line: usize,
    ) -> PtxResult<(u32, u32)> {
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

    fn load_psb_addr_typed(
        &mut self,
        eff64: u32,
        ty: PtxType,
        line: usize,
    ) -> PtxResult<(u32, ValClass)> {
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
        let (elem_ptr, align) = self.psb_ptr_from_addr_64(eff64, vc, line)?;
        let val = self.alloc_id();
        let spv_ty = self.spirv_type(vc);
        push_inst(
            &mut self.fn_body,
            OP_LOAD,
            &[spv_ty, val, elem_ptr, MEM_OPERAND_ALIGNED, align],
        );
        Ok((val, vc))
    }

    fn load_global_typed(
        &mut self,
        base: &str,
        offset: i64,
        ty: PtxType,
        line: usize,
    ) -> PtxResult<(u32, ValClass)> {
        let eff64 = self.resolve_global_addr_64(base, offset, line)?;
        self.load_psb_addr_typed(eff64, ty, line)
    }

    fn store_global_typed(
        &mut self,
        base: &str,
        offset: i64,
        ty: PtxType,
        val: u32,
        line: usize,
    ) -> PtxResult<()> {
        let eff64 = self.resolve_global_addr_64(base, offset, line)?;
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
        let (elem_ptr, align) = self.psb_ptr_from_addr_64(eff64, vc, line)?;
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
        let eff64 = self.resolve_global_addr_64(base, offset, line)?;
        self.psb_ptr_from_addr_64(eff64, vc, line)
    }

    fn emit_mul_hi_64(&mut self, va: u32, vb: u32, signed: bool) -> u32 {
        let mask32 = self.const_u64(0xFFFF_FFFF);
        let c32 = self.const_u64(32);

        let a0 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u64, a0, va, mask32],
        );
        let a1 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u64, a1, va, c32],
        );
        let b0 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u64, b0, vb, mask32],
        );
        let b1 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u64, b1, vb, c32],
        );

        let p00 = self.alloc_id();
        push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u64, p00, a0, b0]);
        let p01 = self.alloc_id();
        push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u64, p01, a0, b1]);
        let p10 = self.alloc_id();
        push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u64, p10, a1, b0]);
        let p11 = self.alloc_id();
        push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u64, p11, a1, b1]);

        let p00_hi = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u64, p00_hi, p00, c32],
        );
        let p01_lo = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u64, p01_lo, p01, mask32],
        );
        let p10_lo = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u64, p10_lo, p10, mask32],
        );
        let mid1 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_IADD,
            &[self.ty_u64, mid1, p00_hi, p01_lo],
        );
        let mid2 = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_IADD,
            &[self.ty_u64, mid2, mid1, p10_lo],
        );
        let carry = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u64, carry, mid2, c32],
        );

        let p01_hi = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u64, p01_hi, p01, c32],
        );
        let p10_hi = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u64, p10_hi, p10, c32],
        );
        let s1 = self.alloc_id();
        push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u64, s1, p11, p01_hi]);
        let s2 = self.alloc_id();
        push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u64, s2, s1, p10_hi]);
        let hi_u = self.alloc_id();
        push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u64, hi_u, s2, carry]);
        if !signed {
            return hi_u;
        }
        let c63 = self.const_u64(63);
        let a_sign = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_ARITHMETIC,
            &[self.ty_u64, a_sign, va, c63],
        );
        let b_sign = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_SHIFT_RIGHT_ARITHMETIC,
            &[self.ty_u64, b_sign, vb, c63],
        );
        let corr_a = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u64, corr_a, a_sign, vb],
        );
        let corr_b = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_BITWISE_AND,
            &[self.ty_u64, corr_b, b_sign, va],
        );
        let d1 = self.alloc_id();
        push_inst(&mut self.fn_body, OP_ISUB, &[self.ty_u64, d1, hi_u, corr_a]);
        let hi_s = self.alloc_id();
        push_inst(&mut self.fn_body, OP_ISUB, &[self.ty_u64, hi_s, d1, corr_b]);
        hi_s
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

    fn lower_block_stmts(&mut self, bb: &crate::cfg::BasicBlock) -> PtxResult<usize> {
        let mut last_line = 0usize;
        for stmt in &bb.stmts {
            if self.terminated {
                break;
            }
            match stmt {
                Statement::Inst(inst) => {
                    last_line = inst.line;
                    self.lower_plain_inst(inst)?;
                }
                Statement::Call(c) => {
                    last_line = c.line;
                    self.lower_extern_call(c)?;
                }
                Statement::RegDecl(_)
                | Statement::SharedDecl(_)
                | Statement::LocalDecl(_)
                | Statement::ParamDecl(_)
                | Statement::Label(_) => {}
            }
        }
        Ok(last_line)
    }

    fn lower_cfg_structured(&mut self, cfg: &ControlFlowGraph) -> PtxResult<()> {
        struct LoopNest<'a> {
            cfg: &'a ControlFlowGraph,
            owner_loop: Vec<Option<usize>>,
            parent_loop: BTreeMap<usize, Option<usize>>,
        }

        impl<'a> LoopNest<'a> {
            fn new(cfg: &'a ControlFlowGraph) -> Self {
                let n = cfg.blocks.len();
                let mut owner_loop = vec![None; n];
                for (b, slot) in owner_loop.iter_mut().enumerate() {
                    if !cfg.reachable[b] {
                        continue;
                    }
                    let mut best: Option<(usize, usize)> = None;
                    for (&h, body) in &cfg.natural_loops {
                        if body.contains(&b) && best.is_none_or(|(_, blen)| body.len() < blen) {
                            best = Some((h, body.len()));
                        }
                    }
                    *slot = best.map(|(h, _)| h);
                }

                let mut parent_loop = BTreeMap::new();
                for (&h, h_body) in &cfg.natural_loops {
                    let mut best: Option<(usize, usize)> = None;
                    for (&p, p_body) in &cfg.natural_loops {
                        if p != h
                            && p_body.len() > h_body.len()
                            && p_body.contains(&h)
                            && best.is_none_or(|(_, blen)| p_body.len() < blen)
                        {
                            best = Some((p, p_body.len()));
                        }
                    }
                    parent_loop.insert(h, best.map(|(p, _)| p));
                }

                Self {
                    cfg,
                    owner_loop,
                    parent_loop,
                }
            }

            fn item_in_scope(&self, b: usize, scope: Option<usize>) -> Option<usize> {
                if let Some(sh) = scope
                    && !self
                        .cfg
                        .natural_loops
                        .get(&sh)
                        .is_some_and(|body| body.contains(&b))
                {
                    return None;
                }
                let owner = self.owner_loop[b];
                if owner == scope {
                    return Some(b);
                }
                let mut c = owner?;
                while let Some(&p) = self.parent_loop.get(&c) {
                    if p == scope {
                        return Some(c);
                    }
                    c = p?;
                }
                None
            }

            fn external_exits_of_loop(&self, h: usize) -> Vec<usize> {
                let Some(body) = self.cfg.natural_loops.get(&h) else {
                    return Vec::new();
                };
                let mut seen = BTreeSet::new();
                let mut exits = Vec::new();
                for &u in body {
                    for &s in &self.cfg.blocks[u].succs {
                        if !body.contains(&s) && self.cfg.reachable[s] && seen.insert(s) {
                            exits.push(s);
                        }
                    }
                }
                exits
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        enum ScopeTarget {
            Internal(usize),
            ContinueLoop,
            External(usize),
            Return,
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum EmitStatus {
            ReachedStop,
            Terminated,
        }

        #[derive(Clone, Copy)]
        struct ScopeRoutes {
            scope_loop: Option<usize>,
            cont_lbl: Option<u32>,
            merge_lbl: Option<u32>,
            exit_sel_var: Option<u32>,
            stop_rep: Option<usize>,
            stop_lbl: Option<u32>,
        }

        struct ScopeGraph {
            rpo: Vec<usize>,
            rpo_pos: BTreeMap<usize, usize>,
            is_loop: BTreeMap<usize, bool>,
            succs: BTreeMap<usize, Vec<usize>>,
            ipdom: BTreeMap<usize, Option<usize>>,
        }

        fn classify_target(
            nest: &LoopNest<'_>,
            scope: Option<usize>,
            target_bb: usize,
        ) -> ScopeTarget {
            if scope == Some(target_bb) {
                return ScopeTarget::ContinueLoop;
            }
            match nest.item_in_scope(target_bb, scope) {
                Some(rep) => ScopeTarget::Internal(rep),
                None => ScopeTarget::External(target_bb),
            }
        }

        fn build_scope_graph(
            nest: &LoopNest<'_>,
            scope: Option<usize>,
            entry_rep: usize,
        ) -> ScopeGraph {
            let mut succs: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            let mut is_loop: BTreeMap<usize, bool> = BTreeMap::new();
            let mut visited = BTreeSet::new();
            let mut postorder = Vec::new();

            let mut stack: Vec<(usize, usize, Vec<usize>)> = Vec::new();
            visited.insert(entry_rep);

            let compute_node = |rep: usize| -> (bool, Vec<usize>) {
                let node_is_loop = scope != Some(rep) && nest.cfg.natural_loops.contains_key(&rep);
                let mut raw_succs = Vec::new();
                if node_is_loop {
                    for ex in nest.external_exits_of_loop(rep) {
                        if let ScopeTarget::Internal(srep) = classify_target(nest, scope, ex)
                            && !raw_succs.contains(&srep)
                        {
                            raw_succs.push(srep);
                        }
                    }
                } else {
                    for &s in &nest.cfg.blocks[rep].succs {
                        if nest.cfg.reachable[s]
                            && let ScopeTarget::Internal(srep) = classify_target(nest, scope, s)
                            && !raw_succs.contains(&srep)
                        {
                            raw_succs.push(srep);
                        }
                    }
                }
                (node_is_loop, raw_succs)
            };

            let (nl, rs) = compute_node(entry_rep);
            is_loop.insert(entry_rep, nl);
            succs.insert(entry_rep, rs.clone());
            stack.push((entry_rep, 0, rs));

            while let Some((rep, idx, node_succs)) = stack.last_mut() {
                if *idx < node_succs.len() {
                    let nxt = node_succs[*idx];
                    *idx += 1;
                    if visited.insert(nxt) {
                        let (nl2, rs2) = compute_node(nxt);
                        is_loop.insert(nxt, nl2);
                        succs.insert(nxt, rs2.clone());
                        stack.push((nxt, 0, rs2));
                    }
                } else {
                    postorder.push(*rep);
                    stack.pop();
                }
            }

            postorder.reverse();
            let rpo = postorder;
            let k = rpo.len();
            let mut rpo_pos = BTreeMap::new();
            for (pos, &rep) in rpo.iter().enumerate() {
                rpo_pos.insert(rep, pos);
            }

            // Determine which scope nodes can exit the scope (reach V_EXIT).
            let mut reaches_exit = vec![false; k];
            for pos in (0..k).rev() {
                let rep = rpo[pos];
                let has_exit_edge = if is_loop[&rep] {
                    let exits = nest.external_exits_of_loop(rep);
                    exits.is_empty()
                        || exits.iter().any(|&ex| {
                            !matches!(classify_target(nest, scope, ex), ScopeTarget::Internal(_))
                        })
                } else {
                    match &nest.cfg.blocks[rep].term {
                        Terminator::Return => true,
                        Terminator::Jump(t) => {
                            !matches!(classify_target(nest, scope, *t), ScopeTarget::Internal(_))
                        }
                        Terminator::CondJump {
                            true_bb, false_bb, ..
                        } => {
                            !matches!(
                                classify_target(nest, scope, *true_bb),
                                ScopeTarget::Internal(_)
                            ) || !matches!(
                                classify_target(nest, scope, *false_bb),
                                ScopeTarget::Internal(_)
                            )
                        }
                    }
                };
                if has_exit_edge || succs[&rep].iter().any(|s| reaches_exit[rpo_pos[s]]) {
                    reaches_exit[pos] = true;
                }
            }

            // Compute immediate post-dominators via reverse-DAG Cooper-Harvey-Kennedy.
            // Indices: 0..k are nodes in RPO; index k is virtual V_EXIT (reverse root, num = 0).
            let rev_num = |idx: usize| -> usize { if idx == k { 0 } else { k - idx } };
            let mut ipdom_idx: Vec<Option<usize>> = vec![None; k + 1];
            ipdom_idx[k] = Some(k);

            let intersect = |mut b1: usize, mut b2: usize, ipdom_idx: &[Option<usize>]| -> usize {
                while b1 != b2 {
                    while rev_num(b1) > rev_num(b2) {
                        b1 = ipdom_idx[b1].unwrap_or(k);
                    }
                    while rev_num(b2) > rev_num(b1) {
                        b2 = ipdom_idx[b2].unwrap_or(k);
                    }
                }
                b1
            };

            let mut changed = true;
            while changed {
                changed = false;
                for pos in (0..k).rev() {
                    if !reaches_exit[pos] {
                        continue;
                    }
                    let rep = rpo[pos];
                    let mut p_succs: Vec<usize> = succs[&rep]
                        .iter()
                        .filter_map(|s| {
                            let sp = rpo_pos[s];
                            reaches_exit[sp].then_some(sp)
                        })
                        .collect();
                    let has_direct_vexit = if is_loop[&rep] {
                        nest.external_exits_of_loop(rep).iter().any(|&ex| {
                            !matches!(classify_target(nest, scope, ex), ScopeTarget::Internal(_))
                        })
                    } else {
                        match &nest.cfg.blocks[rep].term {
                            Terminator::Return => true,
                            Terminator::Jump(t) => !matches!(
                                classify_target(nest, scope, *t),
                                ScopeTarget::Internal(_)
                            ),
                            Terminator::CondJump {
                                true_bb, false_bb, ..
                            } => {
                                !matches!(
                                    classify_target(nest, scope, *true_bb),
                                    ScopeTarget::Internal(_)
                                ) || !matches!(
                                    classify_target(nest, scope, *false_bb),
                                    ScopeTarget::Internal(_)
                                )
                            }
                        }
                    };
                    if has_direct_vexit {
                        p_succs.push(k);
                    }
                    let mut new_ip: Option<usize> = None;
                    for sp in p_succs {
                        if ipdom_idx[sp].is_none() {
                            continue;
                        }
                        new_ip = Some(match new_ip {
                            None => sp,
                            Some(cur) => intersect(sp, cur, &ipdom_idx),
                        });
                    }
                    if new_ip.is_some() && ipdom_idx[pos] != new_ip {
                        ipdom_idx[pos] = new_ip;
                        changed = true;
                    }
                }
            }

            let mut ipdom = BTreeMap::new();
            for (pos, &rep) in rpo.iter().enumerate() {
                ipdom.insert(
                    rep,
                    ipdom_idx[pos].and_then(|idx| (idx < k).then(|| rpo[idx])),
                );
            }

            ScopeGraph {
                rpo,
                rpo_pos,
                is_loop,
                succs,
                ipdom,
            }
        }

        fn reachable_before(
            graph: &ScopeGraph,
            start: usize,
            stop: Option<usize>,
        ) -> BTreeSet<usize> {
            let mut seen = BTreeSet::new();
            if Some(start) == stop {
                return seen;
            }
            let stop_pos = stop.and_then(|s| graph.rpo_pos.get(&s).copied());
            let mut q = VecDeque::new();
            seen.insert(start);
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                for &v in &graph.succs[&u] {
                    if Some(v) == stop {
                        continue;
                    }
                    if let Some(sp) = stop_pos
                        && graph.rpo_pos[&v] >= sp
                    {
                        continue;
                    }
                    if seen.insert(v) {
                        q.push_back(v);
                    }
                }
            }
            seen
        }

        fn emit_route_exit(
            b: &mut SpirvBuilder,
            target: ScopeTarget,
            routes: ScopeRoutes,
            line: usize,
        ) -> PtxResult<()> {
            match target {
                ScopeTarget::Return => {
                    push_inst(&mut b.fn_body, OP_RETURN, &[]);
                    b.terminated = true;
                }
                ScopeTarget::ContinueLoop => {
                    let cont = routes.cont_lbl.ok_or_else(|| PtxError::SemanticError {
                        msg: format!("internal missing loop continue label at line {line}"),
                    })?;
                    push_inst(&mut b.fn_body, OP_BRANCH, &[cont]);
                    b.terminated = true;
                }
                ScopeTarget::External(raw_bb) => {
                    let merge = routes.merge_lbl.ok_or_else(|| PtxError::SemanticError {
                        msg: format!("internal missing loop merge label at line {line}"),
                    })?;
                    if let Some(sv) = routes.exit_sel_var {
                        let code_c = b.const_u32(raw_bb as u32);
                        push_inst(&mut b.fn_body, OP_STORE, &[sv, code_c]);
                    }
                    push_inst(&mut b.fn_body, OP_BRANCH, &[merge]);
                    b.terminated = true;
                }
                ScopeTarget::Internal(rep) => {
                    if Some(rep) == routes.stop_rep
                        && let Some(slbl) = routes.stop_lbl
                    {
                        push_inst(&mut b.fn_body, OP_BRANCH, &[slbl]);
                        b.terminated = true;
                    } else {
                        return Err(PtxError::SemanticError {
                            msg: format!(
                                "internal unrouted internal branch to block {rep} at line {line}"
                            ),
                        });
                    }
                }
            }
            Ok(())
        }

        fn emit_loop_scope(
            b: &mut SpirvBuilder,
            nest: &LoopNest<'_>,
            h: usize,
        ) -> PtxResult<(Vec<usize>, Option<u32>)> {
            let exits = nest.external_exits_of_loop(h);
            let exit_sel_var = if exits.len() > 1 {
                let sv = b.alloc_id();
                push_inst(
                    &mut b.fn_vars,
                    OP_VARIABLE,
                    &[b.ptr_fn_u32, sv, SC_FUNCTION],
                );
                Some(sv)
            } else {
                None
            };

            let hdr_lbl = b.alloc_id();
            let body_lbl = b.alloc_id();
            let cont_lbl = b.alloc_id();
            let merge_lbl = b.alloc_id();

            push_inst(&mut b.fn_body, OP_BRANCH, &[hdr_lbl]);
            push_inst(&mut b.fn_body, OP_LABEL, &[hdr_lbl]);
            push_inst(&mut b.fn_body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
            push_inst(&mut b.fn_body, OP_BRANCH, &[body_lbl]);
            push_inst(&mut b.fn_body, OP_LABEL, &[body_lbl]);
            b.terminated = false;

            let graph = build_scope_graph(nest, Some(h), h);
            let routes = ScopeRoutes {
                scope_loop: Some(h),
                cont_lbl: Some(cont_lbl),
                merge_lbl: Some(merge_lbl),
                exit_sel_var,
                stop_rep: None,
                stop_lbl: None,
            };
            let st = emit_acyclic_region(b, nest, &graph, h, None, routes)?;
            if st == EmitStatus::ReachedStop && !b.terminated {
                push_inst(&mut b.fn_body, OP_BRANCH, &[cont_lbl]);
            }

            push_inst(&mut b.fn_body, OP_LABEL, &[cont_lbl]);
            push_inst(&mut b.fn_body, OP_BRANCH, &[hdr_lbl]);
            push_inst(&mut b.fn_body, OP_LABEL, &[merge_lbl]);
            b.terminated = false;

            Ok((exits, exit_sel_var))
        }

        struct LinearDagCtx<'a> {
            nest: &'a LoopNest<'a>,
            graph: &'a ScopeGraph,
            routes: ScopeRoutes,
            dag_nodes: &'a [usize],
            pc_var: u32,
            init_stored: bool,
            init_t: Option<(u32, ScopeTarget)>,
            init_f: Option<ScopeTarget>,
            local_stop: Option<usize>,
            line: usize,
        }

        fn emit_linearized_dag(
            b: &mut SpirvBuilder,
            ctx: LinearDagCtx<'_>,
        ) -> PtxResult<EmitStatus> {
            let LinearDagCtx {
                nest,
                graph,
                routes,
                dag_nodes,
                pc_var,
                init_stored,
                init_t,
                init_f,
                local_stop,
                line,
            } = ctx;
            const CODE_STOP: u32 = u32::MAX - 1;
            const CODE_CONT: u32 = u32::MAX - 2;
            const CODE_RET: u32 = u32::MAX - 3;

            let mut ext_targets: Vec<ScopeTarget> = Vec::new();
            let mut saw_stop = false;
            let mut register_target = |t: ScopeTarget| {
                if let ScopeTarget::Internal(r) = t {
                    if Some(r) == local_stop {
                        saw_stop = true;
                    }
                } else {
                    if !ext_targets.contains(&t) {
                        ext_targets.push(t);
                    }
                }
            };
            let encode_target = |t: ScopeTarget| -> u32 {
                match t {
                    ScopeTarget::Internal(r) if Some(r) == local_stop => CODE_STOP,
                    ScopeTarget::Internal(r) => r as u32,
                    ScopeTarget::ContinueLoop => CODE_CONT,
                    ScopeTarget::Return => CODE_RET,
                    ScopeTarget::External(raw_bb) => raw_bb as u32,
                }
            };

            if !init_stored && let (Some((cond, ta)), Some(fa)) = (init_t, init_f) {
                register_target(ta);
                register_target(fa);
                let tc = b.const_u32(encode_target(ta));
                let fc = b.const_u32(encode_target(fa));
                let next_pc = b.alloc_id();
                push_inst(
                    &mut b.fn_body,
                    OP_SELECT,
                    &[b.ty_u32, next_pc, cond, tc, fc],
                );
                push_inst(&mut b.fn_body, OP_STORE, &[pc_var, next_pc]);
            }

            for &node_rep in dag_nodes {
                let run_lbl = b.alloc_id();
                let after_lbl = b.alloc_id();
                let pc_val = b.alloc_id();
                push_inst(&mut b.fn_body, OP_LOAD, &[b.ty_u32, pc_val, pc_var]);
                let me_c = b.const_u32(node_rep as u32);
                let is_me = b.alloc_id();
                push_inst(&mut b.fn_body, OP_IEQUAL, &[b.ty_bool, is_me, pc_val, me_c]);
                push_inst(&mut b.fn_body, OP_SELECTION_MERGE, &[after_lbl, 0]);
                push_inst(
                    &mut b.fn_body,
                    OP_BRANCH_CONDITIONAL,
                    &[is_me, run_lbl, after_lbl],
                );
                push_inst(&mut b.fn_body, OP_LABEL, &[run_lbl]);
                b.terminated = false;

                if graph.is_loop[&node_rep] {
                    let (exits, sel_var_opt) = emit_loop_scope(b, nest, node_rep)?;
                    if exits.is_empty() {
                        push_inst(&mut b.fn_body, OP_RETURN, &[]);
                        b.terminated = true;
                    } else if exits.len() == 1 {
                        let ct = classify_target(nest, routes.scope_loop, exits[0]);
                        register_target(ct);
                        let cc = b.const_u32(encode_target(ct));
                        push_inst(&mut b.fn_body, OP_STORE, &[pc_var, cc]);
                        push_inst(&mut b.fn_body, OP_BRANCH, &[after_lbl]);
                    } else {
                        let sv = sel_var_opt.ok_or_else(|| PtxError::SemanticError {
                            msg: "internal missing loop exit selector in DAG".to_string(),
                        })?;
                        // Map raw exit block IDs outside child loop into scope's PC codes
                        for &ex_raw in &exits {
                            let ct = classify_target(nest, routes.scope_loop, ex_raw);
                            register_target(ct);
                            let code = encode_target(ct);
                            if code != ex_raw as u32 {
                                let raw_c = b.const_u32(ex_raw as u32);
                                let new_c = b.const_u32(code);
                                let cur_s = b.alloc_id();
                                push_inst(&mut b.fn_body, OP_LOAD, &[b.ty_u32, cur_s, sv]);
                                let eq = b.alloc_id();
                                push_inst(
                                    &mut b.fn_body,
                                    OP_IEQUAL,
                                    &[b.ty_bool, eq, cur_s, raw_c],
                                );
                                let upd = b.alloc_id();
                                push_inst(
                                    &mut b.fn_body,
                                    OP_SELECT,
                                    &[b.ty_u32, upd, eq, new_c, cur_s],
                                );
                                push_inst(&mut b.fn_body, OP_STORE, &[sv, upd]);
                            }
                        }
                        if sv != pc_var {
                            let fin = b.alloc_id();
                            push_inst(&mut b.fn_body, OP_LOAD, &[b.ty_u32, fin, sv]);
                            push_inst(&mut b.fn_body, OP_STORE, &[pc_var, fin]);
                        }
                        push_inst(&mut b.fn_body, OP_BRANCH, &[after_lbl]);
                    }
                } else {
                    let bb = &nest.cfg.blocks[node_rep];
                    let b_line = b.lower_block_stmts(bb)?;
                    if !b.terminated {
                        match &bb.term {
                            Terminator::Return => {
                                register_target(ScopeTarget::Return);
                                let rc = b.const_u32(CODE_RET);
                                push_inst(&mut b.fn_body, OP_STORE, &[pc_var, rc]);
                                push_inst(&mut b.fn_body, OP_BRANCH, &[after_lbl]);
                            }
                            Terminator::Jump(t) => {
                                let ct = classify_target(nest, routes.scope_loop, *t);
                                register_target(ct);
                                let tc = b.const_u32(encode_target(ct));
                                push_inst(&mut b.fn_body, OP_STORE, &[pc_var, tc]);
                                push_inst(&mut b.fn_body, OP_BRANCH, &[after_lbl]);
                            }
                            Terminator::CondJump {
                                guard,
                                true_bb,
                                false_bb,
                            } => {
                                let ct = classify_target(nest, routes.scope_loop, *true_bb);
                                let cf = classify_target(nest, routes.scope_loop, *false_bb);
                                register_target(ct);
                                register_target(cf);
                                let c = b.load_reg(&guard.reg, ValClass::Bool, b_line)?;
                                let (ta, fa) = if guard.negated { (cf, ct) } else { (ct, cf) };
                                let tc = b.const_u32(encode_target(ta));
                                let fc = b.const_u32(encode_target(fa));
                                let nxt = b.alloc_id();
                                push_inst(&mut b.fn_body, OP_SELECT, &[b.ty_u32, nxt, c, tc, fc]);
                                push_inst(&mut b.fn_body, OP_STORE, &[pc_var, nxt]);
                                push_inst(&mut b.fn_body, OP_BRANCH, &[after_lbl]);
                            }
                        }
                    }
                }

                push_inst(&mut b.fn_body, OP_LABEL, &[after_lbl]);
                b.terminated = false;
            }

            for ext in &ext_targets {
                let take_lbl = b.alloc_id();
                let next_lbl = b.alloc_id();
                let pc_val = b.alloc_id();
                push_inst(&mut b.fn_body, OP_LOAD, &[b.ty_u32, pc_val, pc_var]);
                let ec = b.const_u32(encode_target(*ext));
                let is_ext = b.alloc_id();
                push_inst(&mut b.fn_body, OP_IEQUAL, &[b.ty_bool, is_ext, pc_val, ec]);
                push_inst(&mut b.fn_body, OP_SELECTION_MERGE, &[next_lbl, 0]);
                push_inst(
                    &mut b.fn_body,
                    OP_BRANCH_CONDITIONAL,
                    &[is_ext, take_lbl, next_lbl],
                );
                push_inst(&mut b.fn_body, OP_LABEL, &[take_lbl]);
                b.terminated = false;
                emit_route_exit(b, *ext, routes, line)?;
                push_inst(&mut b.fn_body, OP_LABEL, &[next_lbl]);
                b.terminated = false;
            }

            if saw_stop || ext_targets.is_empty() {
                Ok(EmitStatus::ReachedStop)
            } else {
                // Every path in this DAG exited via `ext_targets`; `next_lbl` is unreachable.
                push_inst(&mut b.fn_body, OP_RETURN, &[]);
                b.terminated = true;
                Ok(EmitStatus::Terminated)
            }
        }

        fn emit_acyclic_region(
            b: &mut SpirvBuilder,
            nest: &LoopNest<'_>,
            graph: &ScopeGraph,
            entry_rep: usize,
            stop_rep: Option<usize>,
            routes: ScopeRoutes,
        ) -> PtxResult<EmitStatus> {
            let mut cur = entry_rep;
            loop {
                if Some(cur) == stop_rep {
                    return Ok(EmitStatus::ReachedStop);
                }

                if graph.is_loop[&cur] {
                    let (exits, sel_var_opt) = emit_loop_scope(b, nest, cur)?;
                    if exits.is_empty() {
                        return Ok(EmitStatus::Terminated);
                    }
                    if exits.len() == 1 {
                        let ct = classify_target(nest, routes.scope_loop, exits[0]);
                        match ct {
                            ScopeTarget::Internal(next_rep) => {
                                cur = next_rep;
                                continue;
                            }
                            other => {
                                emit_route_exit(b, other, routes, 0)?;
                                return Ok(EmitStatus::Terminated);
                            }
                        }
                    }
                    let sv = sel_var_opt.ok_or_else(|| PtxError::SemanticError {
                        msg: "internal missing multi-exit loop selector".to_string(),
                    })?;
                    let mut dag_set = BTreeSet::new();
                    for &ex in &exits {
                        if let ScopeTarget::Internal(r) =
                            classify_target(nest, routes.scope_loop, ex)
                            && Some(r) != stop_rep
                        {
                            dag_set.extend(reachable_before(graph, r, stop_rep));
                        }
                    }
                    let dag_nodes: Vec<usize> = graph
                        .rpo
                        .iter()
                        .copied()
                        .filter(|r| dag_set.contains(r))
                        .collect();
                    // Map raw exit BB IDs outside child loop into scope DAG codes when needed
                    let mut pre_codes = Vec::new();
                    for &ex in &exits {
                        let ct = classify_target(nest, routes.scope_loop, ex);
                        if let ScopeTarget::Internal(r) = ct
                            && Some(r) == stop_rep
                        {
                            pre_codes.push((ex, u32::MAX - 1));
                        } else if matches!(ct, ScopeTarget::ContinueLoop) {
                            pre_codes.push((ex, u32::MAX - 2));
                        } else if let ScopeTarget::Internal(r) = ct
                            && r != ex
                        {
                            pre_codes.push((ex, r as u32));
                        }
                    }
                    for (ex_raw, new_code) in pre_codes {
                        let raw_c = b.const_u32(ex_raw as u32);
                        let new_c = b.const_u32(new_code);
                        let cur_s = b.alloc_id();
                        push_inst(&mut b.fn_body, OP_LOAD, &[b.ty_u32, cur_s, sv]);
                        let eq = b.alloc_id();
                        push_inst(&mut b.fn_body, OP_IEQUAL, &[b.ty_bool, eq, cur_s, raw_c]);
                        let upd = b.alloc_id();
                        push_inst(
                            &mut b.fn_body,
                            OP_SELECT,
                            &[b.ty_u32, upd, eq, new_c, cur_s],
                        );
                        push_inst(&mut b.fn_body, OP_STORE, &[sv, upd]);
                    }
                    return emit_linearized_dag(
                        b,
                        LinearDagCtx {
                            nest,
                            graph,
                            routes,
                            dag_nodes: &dag_nodes,
                            pc_var: sv,
                            init_stored: true,
                            init_t: None,
                            init_f: None,
                            local_stop: stop_rep,
                            line: 0,
                        },
                    );
                }

                let bb = &nest.cfg.blocks[cur];
                let last_line = b.lower_block_stmts(bb)?;
                if b.terminated {
                    return Ok(EmitStatus::Terminated);
                }

                match &bb.term {
                    Terminator::Return => {
                        push_inst(&mut b.fn_body, OP_RETURN, &[]);
                        b.terminated = true;
                        return Ok(EmitStatus::Terminated);
                    }
                    Terminator::Jump(t) => match classify_target(nest, routes.scope_loop, *t) {
                        ScopeTarget::Internal(next_rep) => {
                            cur = next_rep;
                            continue;
                        }
                        other => {
                            emit_route_exit(b, other, routes, last_line)?;
                            return Ok(EmitStatus::Terminated);
                        }
                    },
                    Terminator::CondJump {
                        guard,
                        true_bb,
                        false_bb,
                    } => {
                        let ct = classify_target(nest, routes.scope_loop, *true_bb);
                        let cf = classify_target(nest, routes.scope_loop, *false_bb);
                        if ct == cf {
                            match ct {
                                ScopeTarget::Internal(next_rep) => {
                                    cur = next_rep;
                                    continue;
                                }
                                other => {
                                    emit_route_exit(b, other, routes, last_line)?;
                                    return Ok(EmitStatus::Terminated);
                                }
                            }
                        }

                        let cond = b.load_reg(&guard.reg, ValClass::Bool, last_line)?;
                        let (t_arm, f_arm) = if guard.negated { (cf, ct) } else { (ct, cf) };

                        let is_stop = |arm: ScopeTarget| matches!(arm, ScopeTarget::Internal(r) if Some(r) == stop_rep);
                        let is_active_int = |arm: ScopeTarget| -> Option<usize> {
                            match arm {
                                ScopeTarget::Internal(r) if Some(r) != stop_rep => Some(r),
                                _ => None,
                            }
                        };

                        match (is_active_int(t_arm), is_active_int(f_arm)) {
                            (None, None) => {
                                if is_stop(t_arm) {
                                    let f_blk = b.alloc_id();
                                    let after = b.alloc_id();
                                    push_inst(&mut b.fn_body, OP_SELECTION_MERGE, &[after, 0]);
                                    push_inst(
                                        &mut b.fn_body,
                                        OP_BRANCH_CONDITIONAL,
                                        &[cond, after, f_blk],
                                    );
                                    push_inst(&mut b.fn_body, OP_LABEL, &[f_blk]);
                                    b.terminated = false;
                                    emit_route_exit(b, f_arm, routes, last_line)?;
                                    push_inst(&mut b.fn_body, OP_LABEL, &[after]);
                                    b.terminated = false;
                                    return Ok(EmitStatus::ReachedStop);
                                } else if is_stop(f_arm) {
                                    let t_blk = b.alloc_id();
                                    let after = b.alloc_id();
                                    push_inst(&mut b.fn_body, OP_SELECTION_MERGE, &[after, 0]);
                                    push_inst(
                                        &mut b.fn_body,
                                        OP_BRANCH_CONDITIONAL,
                                        &[cond, t_blk, after],
                                    );
                                    push_inst(&mut b.fn_body, OP_LABEL, &[t_blk]);
                                    b.terminated = false;
                                    emit_route_exit(b, t_arm, routes, last_line)?;
                                    push_inst(&mut b.fn_body, OP_LABEL, &[after]);
                                    b.terminated = false;
                                    return Ok(EmitStatus::ReachedStop);
                                } else {
                                    let t_blk = b.alloc_id();
                                    let f_blk = b.alloc_id();
                                    let dead_merge = b.alloc_id();
                                    push_inst(&mut b.fn_body, OP_SELECTION_MERGE, &[dead_merge, 0]);
                                    push_inst(
                                        &mut b.fn_body,
                                        OP_BRANCH_CONDITIONAL,
                                        &[cond, t_blk, f_blk],
                                    );
                                    push_inst(&mut b.fn_body, OP_LABEL, &[t_blk]);
                                    b.terminated = false;
                                    emit_route_exit(b, t_arm, routes, last_line)?;
                                    push_inst(&mut b.fn_body, OP_LABEL, &[f_blk]);
                                    b.terminated = false;
                                    emit_route_exit(b, f_arm, routes, last_line)?;
                                    push_inst(&mut b.fn_body, OP_LABEL, &[dead_merge]);
                                    push_inst(&mut b.fn_body, OP_RETURN, &[]);
                                    b.terminated = true;
                                    return Ok(EmitStatus::Terminated);
                                }
                            }
                            (Some(arm_rep), None) | (None, Some(arm_rep)) => {
                                let int_is_true = is_active_int(t_arm).is_some();
                                let other = if int_is_true { f_arm } else { t_arm };
                                if is_stop(other) {
                                    let arm_lbl = b.alloc_id();
                                    let merge_lbl = b.alloc_id();
                                    push_inst(&mut b.fn_body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
                                    if int_is_true {
                                        push_inst(
                                            &mut b.fn_body,
                                            OP_BRANCH_CONDITIONAL,
                                            &[cond, arm_lbl, merge_lbl],
                                        );
                                    } else {
                                        push_inst(
                                            &mut b.fn_body,
                                            OP_BRANCH_CONDITIONAL,
                                            &[cond, merge_lbl, arm_lbl],
                                        );
                                    }
                                    push_inst(&mut b.fn_body, OP_LABEL, &[arm_lbl]);
                                    b.terminated = false;
                                    let inner_routes = ScopeRoutes {
                                        stop_rep,
                                        stop_lbl: Some(merge_lbl),
                                        ..routes
                                    };
                                    let st = emit_acyclic_region(
                                        b,
                                        nest,
                                        graph,
                                        arm_rep,
                                        stop_rep,
                                        inner_routes,
                                    )?;
                                    if st == EmitStatus::ReachedStop && !b.terminated {
                                        push_inst(&mut b.fn_body, OP_BRANCH, &[merge_lbl]);
                                    }
                                    push_inst(&mut b.fn_body, OP_LABEL, &[merge_lbl]);
                                    b.terminated = false;
                                    return Ok(EmitStatus::ReachedStop);
                                } else {
                                    let ext_lbl = b.alloc_id();
                                    let cont_lbl = b.alloc_id();
                                    push_inst(&mut b.fn_body, OP_SELECTION_MERGE, &[cont_lbl, 0]);
                                    if int_is_true {
                                        push_inst(
                                            &mut b.fn_body,
                                            OP_BRANCH_CONDITIONAL,
                                            &[cond, cont_lbl, ext_lbl],
                                        );
                                    } else {
                                        push_inst(
                                            &mut b.fn_body,
                                            OP_BRANCH_CONDITIONAL,
                                            &[cond, ext_lbl, cont_lbl],
                                        );
                                    }
                                    push_inst(&mut b.fn_body, OP_LABEL, &[ext_lbl]);
                                    b.terminated = false;
                                    emit_route_exit(b, other, routes, last_line)?;
                                    push_inst(&mut b.fn_body, OP_LABEL, &[cont_lbl]);
                                    b.terminated = false;
                                    cur = arm_rep;
                                    continue;
                                }
                            }
                            (Some(t_rep), Some(f_rep)) => {
                                let m = graph.ipdom.get(&cur).copied().flatten();
                                let local_stop = match (m, stop_rep) {
                                    (Some(mi), Some(si)) => {
                                        if graph.rpo_pos[&mi] <= graph.rpo_pos[&si] {
                                            Some(mi)
                                        } else {
                                            Some(si)
                                        }
                                    }
                                    (Some(mi), None) => Some(mi),
                                    (None, s) => s,
                                };

                                if Some(t_rep) == local_stop || Some(f_rep) == local_stop {
                                    let t_is_skip = Some(t_rep) == local_stop;
                                    let arm_rep = if t_is_skip { f_rep } else { t_rep };
                                    let arm_lbl = b.alloc_id();
                                    let merge_lbl = b.alloc_id();
                                    push_inst(&mut b.fn_body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
                                    if t_is_skip {
                                        push_inst(
                                            &mut b.fn_body,
                                            OP_BRANCH_CONDITIONAL,
                                            &[cond, merge_lbl, arm_lbl],
                                        );
                                    } else {
                                        push_inst(
                                            &mut b.fn_body,
                                            OP_BRANCH_CONDITIONAL,
                                            &[cond, arm_lbl, merge_lbl],
                                        );
                                    }
                                    push_inst(&mut b.fn_body, OP_LABEL, &[arm_lbl]);
                                    b.terminated = false;
                                    let inner_routes = ScopeRoutes {
                                        stop_rep: local_stop,
                                        stop_lbl: Some(merge_lbl),
                                        ..routes
                                    };
                                    let st = emit_acyclic_region(
                                        b,
                                        nest,
                                        graph,
                                        arm_rep,
                                        local_stop,
                                        inner_routes,
                                    )?;
                                    if st == EmitStatus::ReachedStop && !b.terminated {
                                        push_inst(&mut b.fn_body, OP_BRANCH, &[merge_lbl]);
                                    }
                                    push_inst(&mut b.fn_body, OP_LABEL, &[merge_lbl]);
                                    b.terminated = false;
                                    if local_stop == stop_rep {
                                        return Ok(EmitStatus::ReachedStop);
                                    }
                                    cur = local_stop.ok_or_else(|| PtxError::SemanticError {
                                        msg: "internal missing local_stop".to_string(),
                                    })?;
                                    continue;
                                }

                                let reach_t = reachable_before(graph, t_rep, local_stop);
                                let reach_f = reachable_before(graph, f_rep, local_stop);
                                if reach_t.is_disjoint(&reach_f) {
                                    let t_lbl = b.alloc_id();
                                    let f_lbl = b.alloc_id();
                                    let merge_lbl = b.alloc_id();
                                    push_inst(&mut b.fn_body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
                                    push_inst(
                                        &mut b.fn_body,
                                        OP_BRANCH_CONDITIONAL,
                                        &[cond, t_lbl, f_lbl],
                                    );

                                    let inner_routes = ScopeRoutes {
                                        stop_rep: local_stop,
                                        stop_lbl: Some(merge_lbl),
                                        ..routes
                                    };
                                    push_inst(&mut b.fn_body, OP_LABEL, &[t_lbl]);
                                    b.terminated = false;
                                    let st_t = emit_acyclic_region(
                                        b,
                                        nest,
                                        graph,
                                        t_rep,
                                        local_stop,
                                        inner_routes,
                                    )?;
                                    if st_t == EmitStatus::ReachedStop && !b.terminated {
                                        push_inst(&mut b.fn_body, OP_BRANCH, &[merge_lbl]);
                                    }

                                    push_inst(&mut b.fn_body, OP_LABEL, &[f_lbl]);
                                    b.terminated = false;
                                    let st_f = emit_acyclic_region(
                                        b,
                                        nest,
                                        graph,
                                        f_rep,
                                        local_stop,
                                        inner_routes,
                                    )?;
                                    if st_f == EmitStatus::ReachedStop && !b.terminated {
                                        push_inst(&mut b.fn_body, OP_BRANCH, &[merge_lbl]);
                                    }

                                    push_inst(&mut b.fn_body, OP_LABEL, &[merge_lbl]);
                                    b.terminated = false;
                                    if st_t == EmitStatus::Terminated
                                        && st_f == EmitStatus::Terminated
                                    {
                                        if let Some(ls) = local_stop
                                            && Some(ls) != stop_rep
                                        {
                                            cur = ls;
                                            continue;
                                        }
                                        push_inst(&mut b.fn_body, OP_RETURN, &[]);
                                        b.terminated = true;
                                        return Ok(EmitStatus::Terminated);
                                    }
                                    if local_stop == stop_rep {
                                        return Ok(EmitStatus::ReachedStop);
                                    }
                                    cur = local_stop.ok_or_else(|| PtxError::SemanticError {
                                        msg: "internal missing local_stop".to_string(),
                                    })?;
                                    continue;
                                }

                                // Overlapping short-circuit diamond DAG between `cur` and `local_stop`:
                                // emit each node once in topological order with `OpSelectionMerge`,
                                // preserving full lockstep reconvergence at every shared join block.
                                let dag_set: BTreeSet<usize> =
                                    reach_t.union(&reach_f).copied().collect();
                                let dag_nodes: Vec<usize> = graph
                                    .rpo
                                    .iter()
                                    .copied()
                                    .filter(|r| dag_set.contains(r))
                                    .collect();
                                let pc_var = b.alloc_id();
                                push_inst(
                                    &mut b.fn_vars,
                                    OP_VARIABLE,
                                    &[b.ptr_fn_u32, pc_var, SC_FUNCTION],
                                );
                                let st_dag = emit_linearized_dag(
                                    b,
                                    LinearDagCtx {
                                        nest,
                                        graph,
                                        routes,
                                        dag_nodes: &dag_nodes,
                                        pc_var,
                                        init_stored: false,
                                        init_t: Some((cond, t_arm)),
                                        init_f: Some(f_arm),
                                        local_stop,
                                        line: last_line,
                                    },
                                )?;
                                if st_dag == EmitStatus::Terminated {
                                    return Ok(EmitStatus::Terminated);
                                }
                                if local_stop == stop_rep {
                                    return Ok(EmitStatus::ReachedStop);
                                }
                                cur = local_stop.ok_or_else(|| PtxError::SemanticError {
                                    msg: "internal missing local_stop after DAG".to_string(),
                                })?;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        let nest = LoopNest::new(cfg);
        let entry_rep =
            nest.item_in_scope(cfg.entry, None)
                .ok_or_else(|| PtxError::SemanticError {
                    msg: "internal missing entry scope item".to_string(),
                })?;
        let graph = build_scope_graph(&nest, None, entry_rep);
        let routes = ScopeRoutes {
            scope_loop: None,
            cont_lbl: None,
            merge_lbl: None,
            exit_sel_var: None,
            stop_rep: None,
            stop_lbl: None,
        };
        let st = emit_acyclic_region(self, &nest, &graph, entry_rep, None, routes)?;
        if st == EmitStatus::ReachedStop && !self.terminated {
            push_inst(&mut self.fn_body, OP_RETURN, &[]);
            self.terminated = true;
        }
        Ok(())
    }

    fn lower_extern_call(&mut self, c: &crate::ast::CallStmt) -> PtxResult<()> {
        if c.callee != "vprintf" {
            return Err(PtxError::SemanticError {
                msg: format!("uninlined call to `{}` at line {}", c.callee, c.line),
            });
        }
        if let Some(guard) = &c.guard {
            let cond = self.load_reg(&guard.reg, ValClass::Bool, c.line)?;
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
            let unguarded = crate::ast::CallStmt {
                guard: None,
                ..c.clone()
            };
            self.lower_extern_call(&unguarded)?;
            push_inst(&mut self.fn_body, OP_BRANCH, &[merge_lbl]);
            push_inst(&mut self.fn_body, OP_LABEL, &[merge_lbl]);
            return Ok(());
        }
        // In compute SPIR-V there is no host printf buffer; return CUDA standard EOF/error (-1)
        // to any destination register so caller error-check paths behave deterministically.
        for r in &c.ret_regs {
            if let Some(&(_, rty)) = self.reg_vars.get(r) {
                if rty.bit_width() == 64 {
                    let neg1 = self.const_u64(u64::MAX);
                    self.store_reg(r, neg1, ValClass::U64, c.line)?;
                } else {
                    let neg1 = self.const_u32(u32::MAX);
                    self.store_reg(r, neg1, ValClass::U32, c.line)?;
                }
            }
        }
        Ok(())
    }

    fn lower_cfg_state_machine(&mut self, kernel: &KernelEntry) -> PtxResult<()> {
        let cfg = ControlFlowGraph::build(kernel)?;
        let pc_var = self.alloc_id();
        push_inst(
            &mut self.fn_vars,
            OP_VARIABLE,
            &[self.ptr_fn_u32, pc_var, SC_FUNCTION],
        );

        const EXIT_PC: u32 = u32::MAX;
        let entry_c = self.const_u32(cfg.entry as u32);
        push_inst(&mut self.fn_body, OP_STORE, &[pc_var, entry_c]);

        let loop_hdr = self.alloc_id();
        let loop_body = self.alloc_id();
        let switch_merge = self.alloc_id();
        let loop_cont = self.alloc_id();
        let loop_exit = self.alloc_id();
        let default_lbl = self.alloc_id();

        let reachable_ids: Vec<usize> = cfg
            .blocks
            .iter()
            .filter(|b| cfg.reachable.get(b.id).copied().unwrap_or(false))
            .map(|b| b.id)
            .collect();
        let mut case_lbls = BTreeMap::new();
        for &id in &reachable_ids {
            case_lbls.insert(id, self.alloc_id());
        }

        push_inst(&mut self.fn_body, OP_BRANCH, &[loop_hdr]);
        push_inst(&mut self.fn_body, OP_LABEL, &[loop_hdr]);
        let pc_val = self.alloc_id();
        push_inst(&mut self.fn_body, OP_LOAD, &[self.ty_u32, pc_val, pc_var]);
        let exit_c = self.const_u32(EXIT_PC);
        let keep_going = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            OP_ULESS_THAN,
            &[self.ty_bool, keep_going, pc_val, exit_c],
        );
        push_inst(&mut self.fn_body, OP_LOOP_MERGE, &[loop_exit, loop_cont, 0]);
        push_inst(
            &mut self.fn_body,
            OP_BRANCH_CONDITIONAL,
            &[keep_going, loop_body, loop_exit],
        );

        push_inst(&mut self.fn_body, OP_LABEL, &[loop_body]);
        push_inst(&mut self.fn_body, OP_SELECTION_MERGE, &[switch_merge, 0]);
        let mut switch_ops = Vec::with_capacity(2 + reachable_ids.len() * 2);
        switch_ops.push(pc_val);
        switch_ops.push(default_lbl);
        for &id in &reachable_ids {
            switch_ops.push(id as u32);
            switch_ops.push(case_lbls[&id]);
        }
        push_inst(&mut self.fn_body, OP_SWITCH, &switch_ops);

        push_inst(&mut self.fn_body, OP_LABEL, &[default_lbl]);
        push_inst(&mut self.fn_body, OP_STORE, &[pc_var, exit_c]);
        push_inst(&mut self.fn_body, OP_BRANCH, &[switch_merge]);

        for &id in &reachable_ids {
            let bb = &cfg.blocks[id];
            push_inst(&mut self.fn_body, OP_LABEL, &[case_lbls[&id]]);
            self.terminated = false;
            let mut last_line = 0usize;
            for stmt in &bb.stmts {
                if self.terminated {
                    break;
                }
                match stmt {
                    Statement::Inst(inst) => {
                        last_line = inst.line;
                        self.lower_plain_inst(inst)?;
                    }
                    Statement::Call(c) => {
                        last_line = c.line;
                        self.lower_extern_call(c)?;
                    }
                    Statement::RegDecl(_)
                    | Statement::SharedDecl(_)
                    | Statement::LocalDecl(_)
                    | Statement::ParamDecl(_)
                    | Statement::Label(_) => {}
                }
            }
            if !self.terminated {
                match &bb.term {
                    Terminator::Jump(next_bb) => {
                        let next_c = self.const_u32(*next_bb as u32);
                        push_inst(&mut self.fn_body, OP_STORE, &[pc_var, next_c]);
                    }
                    Terminator::CondJump {
                        guard,
                        true_bb,
                        false_bb,
                    } => {
                        let cond = self.load_reg(&guard.reg, ValClass::Bool, last_line)?;
                        let (t_id, f_id) = if guard.negated {
                            (*false_bb, *true_bb)
                        } else {
                            (*true_bb, *false_bb)
                        };
                        let tc = self.const_u32(t_id as u32);
                        let fc = self.const_u32(f_id as u32);
                        let next_pc = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_SELECT,
                            &[self.ty_u32, next_pc, cond, tc, fc],
                        );
                        push_inst(&mut self.fn_body, OP_STORE, &[pc_var, next_pc]);
                    }
                    Terminator::Return => {
                        push_inst(&mut self.fn_body, OP_STORE, &[pc_var, exit_c]);
                    }
                }
                push_inst(&mut self.fn_body, OP_BRANCH, &[switch_merge]);
            }
        }

        push_inst(&mut self.fn_body, OP_LABEL, &[switch_merge]);
        push_inst(&mut self.fn_body, OP_BRANCH, &[loop_cont]);
        push_inst(&mut self.fn_body, OP_LABEL, &[loop_cont]);
        push_inst(&mut self.fn_body, OP_BRANCH, &[loop_hdr]);
        push_inst(&mut self.fn_body, OP_LABEL, &[loop_exit]);
        push_inst(&mut self.fn_body, OP_RETURN, &[]);
        self.terminated = true;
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
                let src = inst
                    .operands
                    .get(1)
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!(
                            "{} missing source operand at line {}",
                            inst.opcode, inst.line
                        ),
                    })?;
                if inst.opcode == "mov"
                    && let Some(Operand::Vector(dst_elems)) = inst.operands.first()
                {
                    let total_bits = ty.bit_width();
                    let k = dst_elems.len() as u32;
                    if k == 0 || !total_bits.is_multiple_of(k) {
                        return Err(PtxError::SemanticError {
                            msg: format!(
                                "invalid vector unpack width {total_bits}/{k} at line {}",
                                inst.line
                            ),
                        });
                    }
                    let elem_bits = total_bits / k;
                    let src_vc = if total_bits == 64 {
                        ValClass::U64
                    } else {
                        ValClass::U32
                    };
                    let src_val = self.load_operand(src, src_vc, inst.line)?;
                    let mask_val = if elem_bits < 32 {
                        Some((1u32 << elem_bits) - 1)
                    } else {
                        None
                    };
                    for (idx, d) in dst_elems.iter().enumerate() {
                        let shift_bits = (idx as u32) * elem_bits;
                        let part32 = if total_bits == 64 {
                            let shifted64 = if shift_bits > 0 {
                                let sc = self.const_u64(u64::from(shift_bits));
                                let t = self.alloc_id();
                                push_inst(
                                    &mut self.fn_body,
                                    OP_SHIFT_RIGHT_LOGICAL,
                                    &[self.ty_u64, t, src_val, sc],
                                );
                                t
                            } else {
                                src_val
                            };
                            let tr = self.alloc_id();
                            push_inst(
                                &mut self.fn_body,
                                OP_UCONVERT,
                                &[self.ty_u32, tr, shifted64],
                            );
                            tr
                        } else if shift_bits > 0 {
                            let sc = self.const_u32(shift_bits);
                            let t = self.alloc_id();
                            push_inst(
                                &mut self.fn_body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[self.ty_u32, t, src_val, sc],
                            );
                            t
                        } else {
                            src_val
                        };
                        let masked = if let Some(mv) = mask_val {
                            let mc = self.const_u32(mv);
                            let t = self.alloc_id();
                            push_inst(
                                &mut self.fn_body,
                                OP_BITWISE_AND,
                                &[self.ty_u32, t, part32, mc],
                            );
                            t
                        } else {
                            part32
                        };
                        match d {
                            Operand::Reg(r) if r != "_" => {
                                self.store_reg(r, masked, ValClass::U32, inst.line)?;
                            }
                            Operand::Reg(_) => {}
                            Operand::Symbol(s) if s == "_" => {}
                            _ => {
                                return Err(PtxError::SemanticError {
                                    msg: format!(
                                        "mov vector unpack expects register operands at line {}",
                                        inst.line
                                    ),
                                });
                            }
                        }
                    }
                } else {
                    let dst = Self::expect_dst_reg(inst)?.to_string();
                    let val = if let Operand::Vector(src_elems) = src {
                        self.load_vector_packed(src_elems, vc, ty.bit_width(), inst.line)?
                    } else if ty == PtxType::F16
                        && let Operand::FloatLit(fv) = src
                    {
                        let f32_c = self.const_f32(*fv as f32);
                        self.f32_to_f16_bits(f32_c)
                    } else {
                        self.load_operand(src, vc, inst.line)?
                    };
                    self.store_reg_typed(&dst, val, vc, ty.is_signed_int(), inst.line)?;
                }
            }
            "ld" => {
                let ty = Self::inst_type(inst)?;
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
                let Operand::Address { base, offset } = addr else {
                    return Err(PtxError::SemanticError {
                        msg: format!("ld expects [addr] operand at line {}", inst.line),
                    });
                };
                let stride = i64::from(ty.byte_size());
                if inst.modifiers.iter().any(|m| m == ".param") {
                    if self.local_byte_offsets.contains_key(base) {
                        for (lane, dst_r) in dst_regs.iter().enumerate() {
                            let lane_off = *offset + (lane as i64) * stride;
                            let (val, loaded_vc) =
                                self.load_local_typed(base, lane_off, ty, inst.line)?;
                            self.store_reg_typed(
                                dst_r,
                                val,
                                loaded_vc,
                                ty.is_signed_int(),
                                inst.line,
                            )?;
                        }
                    } else if let Some(&(member_idx, pty)) = self.param_info.get(base) {
                        if self.arg_abi == ArgAbi::PushConstant {
                            if *offset != 0 || dst_regs.len() != 1 {
                                return Err(PtxError::UnsupportedInstruction {
                                    line: inst.line,
                                    opcode: "ld.param+offset".to_string(),
                                });
                            }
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
                            .ok_or_else(|| {
                                PtxError::SemanticError {
                                    msg: format!(
                                        "unsupported param type {pty:?} at line {}",
                                        inst.line
                                    ),
                                }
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
                            self.store_reg_typed(
                                &dst_regs[0],
                                val,
                                pvc,
                                pty.is_signed_int(),
                                inst.line,
                            )?;
                        } else {
                            let p_off = *self.param_byte_offsets.get(base).ok_or_else(|| {
                                PtxError::SemanticError {
                                    msg: format!(
                                        "missing arg buffer offset for `{base}` at line {}",
                                        inst.line
                                    ),
                                }
                            })?;
                            let m =
                                self.arg_buf_ptr_member
                                    .ok_or_else(|| PtxError::SemanticError {
                                        msg: format!(
                                            "missing arg_buf_ptr member for `{base}` at line {}",
                                            inst.line
                                        ),
                                    })?;
                            let arg_base = self.load_pc_member_u64(m)?;
                            for (lane, dst_r) in dst_regs.iter().enumerate() {
                                let total_off = i64::from(p_off) + *offset + (lane as i64) * stride;
                                let eff64 = if total_off != 0 {
                                    let oc = self.const_u64(total_off as u64);
                                    let s = self.alloc_id();
                                    push_inst(
                                        &mut self.fn_body,
                                        OP_IADD,
                                        &[self.ty_u64, s, arg_base, oc],
                                    );
                                    s
                                } else {
                                    arg_base
                                };
                                let (val, loaded_vc) =
                                    self.load_psb_addr_typed(eff64, ty, inst.line)?;
                                self.store_reg_typed(
                                    dst_r,
                                    val,
                                    loaded_vc,
                                    ty.is_signed_int(),
                                    inst.line,
                                )?;
                            }
                        }
                    } else if base.starts_with('%') {
                        for (lane, dst_r) in dst_regs.iter().enumerate() {
                            let lane_off = *offset + (lane as i64) * stride;
                            let (val, loaded_vc) =
                                self.load_global_typed(base, lane_off, ty, inst.line)?;
                            self.store_reg_typed(
                                dst_r,
                                val,
                                loaded_vc,
                                ty.is_signed_int(),
                                inst.line,
                            )?;
                        }
                    } else {
                        return Err(PtxError::SemanticError {
                            msg: format!("unknown kernel parameter `{base}` at line {}", inst.line),
                        });
                    }
                } else if inst.modifiers.iter().any(|m| m == ".shared")
                    || (!inst
                        .modifiers
                        .iter()
                        .any(|m| m == ".global" || m == ".const" || m == ".local")
                        && self.shared_byte_offsets.contains_key(base))
                {
                    for (lane, dst_r) in dst_regs.iter().enumerate() {
                        let lane_off = *offset + (lane as i64) * stride;
                        let (val, loaded_vc) =
                            self.load_shared_typed(base, lane_off, ty, inst.line)?;
                        self.store_reg_typed(dst_r, val, loaded_vc, ty.is_signed_int(), inst.line)?;
                    }
                } else if inst.modifiers.iter().any(|m| m == ".local")
                    || (!inst
                        .modifiers
                        .iter()
                        .any(|m| m == ".global" || m == ".const")
                        && self.local_byte_offsets.contains_key(base))
                {
                    for (lane, dst_r) in dst_regs.iter().enumerate() {
                        let lane_off = *offset + (lane as i64) * stride;
                        let (val, loaded_vc) =
                            self.load_local_typed(base, lane_off, ty, inst.line)?;
                        self.store_reg_typed(dst_r, val, loaded_vc, ty.is_signed_int(), inst.line)?;
                    }
                } else {
                    // .global, .const, or generic address space (PhysicalStorageBuffer64)
                    for (lane, dst_r) in dst_regs.iter().enumerate() {
                        let lane_off = *offset + (lane as i64) * stride;
                        let (val, loaded_vc) =
                            self.load_global_typed(base, lane_off, ty, inst.line)?;
                        self.store_reg_typed(dst_r, val, loaded_vc, ty.is_signed_int(), inst.line)?;
                    }
                }
            }
            "st" => {
                let ty = Self::inst_type(inst)?;
                let vc = ValClass::from_ptx(ty)?;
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
                let is_global = inst.modifiers.iter().any(|m| m == ".global");
                let is_shared = inst.modifiers.iter().any(|m| m == ".shared");
                let is_local = inst.modifiers.iter().any(|m| m == ".local");
                let is_param = inst.modifiers.iter().any(|m| m == ".param");
                if is_param {
                    if !self.local_byte_offsets.contains_key(base) {
                        return Err(PtxError::UnsupportedInstruction {
                            line: inst.line,
                            opcode: "st.param".to_string(),
                        });
                    }
                    for (lane, src) in src_ops.iter().enumerate() {
                        let val = self.load_operand(src, vc, inst.line)?;
                        let lane_off = *offset + (lane as i64) * stride;
                        self.store_local_typed(base, lane_off, ty, val, vc, inst.line)?;
                    }
                } else if is_shared
                    || (!is_global && !is_local && self.shared_byte_offsets.contains_key(base))
                {
                    for (lane, src) in src_ops.iter().enumerate() {
                        let val = self.load_operand(src, vc, inst.line)?;
                        let lane_off = *offset + (lane as i64) * stride;
                        self.store_shared_typed(base, lane_off, ty, val, vc, inst.line)?;
                    }
                } else if is_local || (!is_global && self.local_byte_offsets.contains_key(base)) {
                    for (lane, src) in src_ops.iter().enumerate() {
                        let val = self.load_operand(src, vc, inst.line)?;
                        let lane_off = *offset + (lane as i64) * stride;
                        self.store_local_typed(base, lane_off, ty, val, vc, inst.line)?;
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
                if inst.modifiers.iter().any(|m| m == ".f16x2")
                    && matches!(inst.opcode.as_str(), "add" | "sub")
                {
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
                    let va = self.load_operand(a, ValClass::U32, inst.line)?;
                    let vb = self.load_operand(b, ValClass::U32, inst.line)?;
                    let v2a = self.alloc_id();
                    let v2b = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            v2a,
                            self.glsl_ext_id,
                            GLSL_UNPACK_HALF_2X16,
                            va,
                        ],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            v2b,
                            self.glsl_ext_id,
                            GLSL_UNPACK_HALF_2X16,
                            vb,
                        ],
                    );
                    let fop = if inst.opcode == "add" {
                        OP_FADD
                    } else {
                        OP_FSUB
                    };
                    let vres = self.alloc_id();
                    push_inst(&mut self.fn_body, fop, &[self.ty_v2f32, vres, v2a, v2b]);
                    let packed = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_u32,
                            packed,
                            self.glsl_ext_id,
                            GLSL_PACK_HALF_2X16,
                            vres,
                        ],
                    );
                    self.store_reg(&dst, packed, ValClass::U32, inst.line)?;
                    return Ok(());
                }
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
                let mut va = self.load_operand(a, vc, inst.line)?;
                let mut vb = if matches!(inst.opcode.as_str(), "shl" | "shr") {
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
                    if inst.opcode == "shr" && ty.bit_width() < 32 {
                        va = self.normalize_sub32(va, ty);
                    }
                    if matches!(inst.opcode.as_str(), "add" | "sub" | "and" | "or" | "xor")
                        && vc == ValClass::Bool
                    {
                        let op = match inst.opcode.as_str() {
                            "and" => OP_LOGICAL_AND,
                            "or" => OP_LOGICAL_OR,
                            "xor" => OP_LOGICAL_NOT_EQUAL,
                            _ => {
                                return Err(PtxError::UnsupportedInstruction {
                                    line: inst.line,
                                    opcode: format!("{}{}", inst.opcode, inst.modifiers.concat()),
                                });
                            }
                        };
                        let res = self.alloc_id();
                        push_inst(&mut self.fn_body, op, &[self.ty_bool, res, va, vb]);
                        self.store_reg(&dst, res, ValClass::Bool, inst.line)?;
                        return Ok(());
                    }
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
                    if ty.bit_width() < 32 && !ty.is_float() {
                        vb = self.normalize_sub32(vb, ty);
                    }
                    let res = self.alloc_id();
                    let spv_ty = self.spirv_type(vc);
                    push_inst(&mut self.fn_body, op, &[spv_ty, res, va, vb]);
                    let out_res = if ty.bit_width() < 32 && !ty.is_float() {
                        self.normalize_sub32(res, ty)
                    } else {
                        res
                    };
                    self.store_reg_typed(&dst, out_res, vc, ty.is_signed_int(), inst.line)?;
                }
            }
            "mul" => {
                if inst.modifiers.iter().any(|m| m == ".f16x2") {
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
                    let va = self.load_operand(a, ValClass::U32, inst.line)?;
                    let vb = self.load_operand(b, ValClass::U32, inst.line)?;
                    let v2a = self.alloc_id();
                    let v2b = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            v2a,
                            self.glsl_ext_id,
                            GLSL_UNPACK_HALF_2X16,
                            va,
                        ],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            v2b,
                            self.glsl_ext_id,
                            GLSL_UNPACK_HALF_2X16,
                            vb,
                        ],
                    );
                    let vres = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_FMUL, &[self.ty_v2f32, vres, v2a, v2b]);
                    let packed = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_u32,
                            packed,
                            self.glsl_ext_id,
                            GLSL_PACK_HALF_2X16,
                            vres,
                        ],
                    );
                    self.store_reg(&dst, packed, ValClass::U32, inst.line)?;
                    return Ok(());
                }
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
                    match ty {
                        PtxType::U16 | PtxType::S16 => {
                            let na = self.normalize_sub32(va, ty);
                            let nb = self.normalize_sub32(vb, ty);
                            let res = self.alloc_id();
                            push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u32, res, na, nb]);
                            self.store_reg_typed(
                                &dst,
                                res,
                                ValClass::U32,
                                ty.is_signed_int(),
                                inst.line,
                            )?;
                        }
                        PtxType::U32 | PtxType::S32 => {
                            let conv_op = if ty.is_signed_int() {
                                OP_SCONVERT
                            } else {
                                OP_UCONVERT
                            };
                            let ea = self.alloc_id();
                            let eb = self.alloc_id();
                            let res = self.alloc_id();
                            push_inst(&mut self.fn_body, conv_op, &[self.ty_u64, ea, va]);
                            push_inst(&mut self.fn_body, conv_op, &[self.ty_u64, eb, vb]);
                            push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u64, res, ea, eb]);
                            self.store_reg(&dst, res, ValClass::U64, inst.line)?;
                        }
                        _ => {
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("mul{}", inst.modifiers.concat()),
                            });
                        }
                    }
                } else if inst.modifiers.iter().any(|m| m == ".hi") {
                    match ty {
                        PtxType::U32 | PtxType::S32 => {
                            let conv_op = if ty.is_signed_int() {
                                OP_SCONVERT
                            } else {
                                OP_UCONVERT
                            };
                            let ea = self.alloc_id();
                            let eb = self.alloc_id();
                            let prod = self.alloc_id();
                            push_inst(&mut self.fn_body, conv_op, &[self.ty_u64, ea, va]);
                            push_inst(&mut self.fn_body, conv_op, &[self.ty_u64, eb, vb]);
                            push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u64, prod, ea, eb]);
                            let c32 = self.const_u64(32);
                            let hi64 = self.alloc_id();
                            push_inst(
                                &mut self.fn_body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[self.ty_u64, hi64, prod, c32],
                            );
                            let res32 = self.alloc_id();
                            push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u32, res32, hi64]);
                            self.store_reg_typed(
                                &dst,
                                res32,
                                ValClass::U32,
                                ty.is_signed_int(),
                                inst.line,
                            )?;
                        }
                        PtxType::U64 | PtxType::S64 => {
                            let hi = self.emit_mul_hi_64(va, vb, ty.is_signed_int());
                            self.store_reg(&dst, hi, ValClass::U64, inst.line)?;
                        }
                        PtxType::U16 | PtxType::S16 => {
                            let na = self.normalize_sub32(va, ty);
                            let nb = self.normalize_sub32(vb, ty);
                            let prod = self.alloc_id();
                            push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u32, prod, na, nb]);
                            let c16 = self.const_u32(16);
                            let hi16 = self.alloc_id();
                            push_inst(
                                &mut self.fn_body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[self.ty_u32, hi16, prod, c16],
                            );
                            let out = self.normalize_sub32(hi16, ty);
                            self.store_reg_typed(
                                &dst,
                                out,
                                ValClass::U32,
                                ty.is_signed_int(),
                                inst.line,
                            )?;
                        }
                        _ => {
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("mul{}", inst.modifiers.concat()),
                            });
                        }
                    }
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
                    let out = if ty.bit_width() < 32 && !ty.is_float() {
                        self.normalize_sub32(res, ty)
                    } else {
                        res
                    };
                    self.store_reg_typed(&dst, out, vc, ty.is_signed_int(), inst.line)?;
                }
            }
            "mad" => {
                if inst.modifiers.iter().any(|m| m == ".f16x2") {
                    let dst = Self::expect_dst_reg(inst)?.to_string();
                    let a = inst
                        .operands
                        .get(1)
                        .ok_or_else(|| PtxError::SemanticError {
                            msg: format!("mad missing a at line {}", inst.line),
                        })?;
                    let b = inst
                        .operands
                        .get(2)
                        .ok_or_else(|| PtxError::SemanticError {
                            msg: format!("mad missing b at line {}", inst.line),
                        })?;
                    let c = inst
                        .operands
                        .get(3)
                        .ok_or_else(|| PtxError::SemanticError {
                            msg: format!("mad missing c at line {}", inst.line),
                        })?;
                    let va = self.load_operand(a, ValClass::U32, inst.line)?;
                    let vb = self.load_operand(b, ValClass::U32, inst.line)?;
                    let vc_id = self.load_operand(c, ValClass::U32, inst.line)?;
                    let v2a = self.alloc_id();
                    let v2b = self.alloc_id();
                    let v2c = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            v2a,
                            self.glsl_ext_id,
                            GLSL_UNPACK_HALF_2X16,
                            va,
                        ],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            v2b,
                            self.glsl_ext_id,
                            GLSL_UNPACK_HALF_2X16,
                            vb,
                        ],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            v2c,
                            self.glsl_ext_id,
                            GLSL_UNPACK_HALF_2X16,
                            vc_id,
                        ],
                    );
                    let vres = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            vres,
                            self.glsl_ext_id,
                            GLSL_FMA,
                            v2a,
                            v2b,
                            v2c,
                        ],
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
                            vres,
                        ],
                    );
                    self.store_reg(&dst, packed, ValClass::U32, inst.line)?;
                    return Ok(());
                }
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
                    match ty {
                        PtxType::U16 | PtxType::S16 => {
                            let na = self.normalize_sub32(va, ty);
                            let nb = self.normalize_sub32(vb, ty);
                            let vc32 = self.load_operand(c, ValClass::U32, inst.line)?;
                            let prod = self.alloc_id();
                            let res = self.alloc_id();
                            push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u32, prod, na, nb]);
                            push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u32, res, prod, vc32]);
                            self.store_reg_typed(
                                &dst,
                                res,
                                ValClass::U32,
                                ty.is_signed_int(),
                                inst.line,
                            )?;
                        }
                        PtxType::U32 | PtxType::S32 => {
                            let conv_op = if ty.is_signed_int() {
                                OP_SCONVERT
                            } else {
                                OP_UCONVERT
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
                        }
                        _ => {
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("mad{}", inst.modifiers.concat()),
                            });
                        }
                    }
                } else if inst.modifiers.iter().any(|m| m == ".hi") {
                    let vc_id = self.load_operand(c, vc, inst.line)?;
                    match ty {
                        PtxType::U32 | PtxType::S32 => {
                            let conv_op = if ty.is_signed_int() {
                                OP_SCONVERT
                            } else {
                                OP_UCONVERT
                            };
                            let ea = self.alloc_id();
                            let eb = self.alloc_id();
                            let prod = self.alloc_id();
                            push_inst(&mut self.fn_body, conv_op, &[self.ty_u64, ea, va]);
                            push_inst(&mut self.fn_body, conv_op, &[self.ty_u64, eb, vb]);
                            push_inst(&mut self.fn_body, OP_IMUL, &[self.ty_u64, prod, ea, eb]);
                            let c32 = self.const_u64(32);
                            let hi64 = self.alloc_id();
                            push_inst(
                                &mut self.fn_body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[self.ty_u64, hi64, prod, c32],
                            );
                            let hi32 = self.alloc_id();
                            push_inst(&mut self.fn_body, OP_UCONVERT, &[self.ty_u32, hi32, hi64]);
                            let res = self.alloc_id();
                            push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u32, res, hi32, vc_id]);
                            self.store_reg_typed(
                                &dst,
                                res,
                                ValClass::U32,
                                ty.is_signed_int(),
                                inst.line,
                            )?;
                        }
                        PtxType::U64 | PtxType::S64 => {
                            let hi = self.emit_mul_hi_64(va, vb, ty.is_signed_int());
                            let res = self.alloc_id();
                            push_inst(&mut self.fn_body, OP_IADD, &[self.ty_u64, res, hi, vc_id]);
                            self.store_reg(&dst, res, ValClass::U64, inst.line)?;
                        }
                        _ => {
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("mad{}", inst.modifiers.concat()),
                            });
                        }
                    }
                } else if ty == PtxType::F16 {
                    let vc_id = self.load_operand(c, ValClass::U32, inst.line)?;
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
                    self.store_reg_typed(&dst, res, vc, ty.is_signed_int(), inst.line)?;
                }
            }
            "fma" => {
                if inst.modifiers.iter().any(|m| m == ".f16x2") {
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
                    let va = self.load_operand(a, ValClass::U32, inst.line)?;
                    let vb = self.load_operand(b, ValClass::U32, inst.line)?;
                    let vc_id = self.load_operand(c, ValClass::U32, inst.line)?;
                    let v2a = self.alloc_id();
                    let v2b = self.alloc_id();
                    let v2c = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            v2a,
                            self.glsl_ext_id,
                            GLSL_UNPACK_HALF_2X16,
                            va,
                        ],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            v2b,
                            self.glsl_ext_id,
                            GLSL_UNPACK_HALF_2X16,
                            vb,
                        ],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            v2c,
                            self.glsl_ext_id,
                            GLSL_UNPACK_HALF_2X16,
                            vc_id,
                        ],
                    );
                    let vres = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[
                            self.ty_v2f32,
                            vres,
                            self.glsl_ext_id,
                            GLSL_FMA,
                            v2a,
                            v2b,
                            v2c,
                        ],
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
                            vres,
                        ],
                    );
                    self.store_reg(&dst, packed, ValClass::U32, inst.line)?;
                    return Ok(());
                }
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
                let mut va = self.load_operand(a, vc, inst.line)?;
                let mut vb = self.load_operand(b, vc, inst.line)?;
                if ty.bit_width() < 32 && !ty.is_float() {
                    va = self.normalize_sub32(va, ty);
                    vb = self.normalize_sub32(vb, ty);
                }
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
                let out = if ty.bit_width() < 32 && !ty.is_float() {
                    self.normalize_sub32(res, ty)
                } else {
                    res
                };
                self.store_reg_typed(&dst, out, vc, ty.is_signed_int(), inst.line)?;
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
                let mut va = self.load_operand(a, vc, inst.line)?;
                if ty == PtxType::F16 {
                    let sign_bit = self.const_u32(0x8000);
                    let res = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_XOR,
                        &[self.ty_u32, res, va, sign_bit],
                    );
                    self.store_reg(&dst, res, ValClass::U32, inst.line)?;
                    return Ok(());
                }
                if ty.bit_width() < 32 && !ty.is_float() {
                    va = self.normalize_sub32(va, ty);
                }
                let op = if ty.is_float() {
                    OP_FNEGATE
                } else {
                    OP_SNEGATE
                };
                let spv_ty = self.spirv_type(vc);
                let res = self.alloc_id();
                push_inst(&mut self.fn_body, op, &[spv_ty, res, va]);
                self.store_reg_typed(&dst, res, vc, ty.is_signed_int(), inst.line)?;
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
                let mut va = self.load_operand(a, vc, inst.line)?;
                if ty == PtxType::F16 {
                    let clear_sign = self.const_u32(0x7FFF);
                    let res = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, res, va, clear_sign],
                    );
                    self.store_reg(&dst, res, ValClass::U32, inst.line)?;
                    return Ok(());
                }
                if ty.bit_width() < 32 && !ty.is_float() {
                    va = self.normalize_sub32(va, ty);
                }
                let ext_op = if ty.is_float() { GLSL_FABS } else { GLSL_SABS };
                let spv_ty = self.spirv_type(vc);
                let res = self.alloc_id();
                push_inst(
                    &mut self.fn_body,
                    OP_EXT_INST,
                    &[spv_ty, res, self.glsl_ext_id, ext_op, va],
                );
                self.store_reg_typed(&dst, res, vc, ty.is_signed_int(), inst.line)?;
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
                let mut va = self.load_operand(a, vc, inst.line)?;
                let mut vb = self.load_operand(b, vc, inst.line)?;
                if ty == PtxType::F16 {
                    let fa = self.f16_bits_to_f32(va);
                    let fb = self.f16_bits_to_f32(vb);
                    let ext_op = if inst.opcode == "min" {
                        GLSL_FMIN
                    } else {
                        GLSL_FMAX
                    };
                    let fres = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[self.ty_f32, fres, self.glsl_ext_id, ext_op, fa, fb],
                    );
                    let hres = self.f32_to_f16_bits(fres);
                    self.store_reg(&dst, hres, ValClass::U32, inst.line)?;
                    return Ok(());
                }
                if ty.bit_width() < 32 && !ty.is_float() {
                    va = self.normalize_sub32(va, ty);
                    vb = self.normalize_sub32(vb, ty);
                }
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
                self.store_reg_typed(&dst, res, vc, ty.is_signed_int(), inst.line)?;
            }
            "sqrt" | "rsqrt" | "ex2" | "rcp" | "lg2" | "sin" | "cos" => {
                let ty = Self::inst_type(inst)?;
                if !matches!(ty, PtxType::F32 | PtxType::F16)
                    && !(ty == PtxType::F64 && matches!(inst.opcode.as_str(), "rcp" | "sqrt"))
                {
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
                if ty == PtxType::F64 {
                    let va = self.load_operand(a, ValClass::F64, inst.line)?;
                    let f64_ty = self.spirv_type(ValClass::F64);
                    let res = self.alloc_id();
                    if inst.opcode == "rcp" {
                        let one = self.const_f64(1.0);
                        push_inst(&mut self.fn_body, OP_FDIV, &[f64_ty, res, one, va]);
                    } else {
                        push_inst(
                            &mut self.fn_body,
                            OP_EXT_INST,
                            &[f64_ty, res, self.glsl_ext_id, GLSL_SQRT, va],
                        );
                    }
                    self.store_reg(&dst, res, ValClass::F64, inst.line)?;
                } else {
                    let va = if ty == PtxType::F16 {
                        let h = self.load_operand(a, ValClass::U32, inst.line)?;
                        self.f16_bits_to_f32(h)
                    } else {
                        self.load_operand(a, ValClass::F32, inst.line)?
                    };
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
                    if ty == PtxType::F16 {
                        let hres = self.f32_to_f16_bits(res);
                        self.store_reg(&dst, hres, ValClass::U32, inst.line)?;
                    } else {
                        self.store_reg(&dst, res, ValClass::F32, inst.line)?;
                    }
                }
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
                let mut vs = self.load_operand(src, svc, inst.line)?;
                if !src_ty.is_float() && src_ty.bit_width() < 32 {
                    vs = self.normalize_sub32(vs, src_ty);
                }
                let round_ext = inst.modifiers.iter().find_map(|m| match m.as_str() {
                    ".rzi" => Some(GLSL_TRUNC),
                    ".rni" => Some(GLSL_ROUND_EVEN),
                    ".rmi" => Some(GLSL_FLOOR),
                    ".rpi" => Some(GLSL_CEIL),
                    _ => None,
                });
                let mut res = if src_ty == PtxType::F16 && dst_ty == PtxType::F32 {
                    self.f16_bits_to_f32(vs)
                } else if src_ty == PtxType::F32 && dst_ty == PtxType::F16 {
                    let f32_rounded = if let Some(rop) = round_ext {
                        let r = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_EXT_INST,
                            &[self.ty_f32, r, self.glsl_ext_id, rop, vs],
                        );
                        r
                    } else {
                        vs
                    };
                    self.f32_to_f16_bits(f32_rounded)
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
                } else if src_ty == PtxType::F16 && !dst_ty.is_float() {
                    let f32_v = self.f16_bits_to_f32(vs);
                    let rounded = if let Some(rop) = round_ext
                        && rop != GLSL_TRUNC
                    {
                        let r = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_EXT_INST,
                            &[self.ty_f32, r, self.glsl_ext_id, rop, f32_v],
                        );
                        r
                    } else {
                        f32_v
                    };
                    let op = if dst_ty.is_signed_int() {
                        OP_CONVERT_F_TO_S
                    } else {
                        OP_CONVERT_F_TO_U
                    };
                    let tmp = self.alloc_id();
                    let dst_spv = self.spirv_type(dvc);
                    push_inst(&mut self.fn_body, op, &[dst_spv, tmp, rounded]);
                    tmp
                } else if !src_ty.is_float() && dst_ty == PtxType::F16 {
                    let op = if src_ty.is_signed_int() {
                        OP_CONVERT_S_TO_F
                    } else {
                        OP_CONVERT_U_TO_F
                    };
                    let f32_v = self.alloc_id();
                    push_inst(&mut self.fn_body, op, &[self.ty_f32, f32_v, vs]);
                    self.f32_to_f16_bits(f32_v)
                } else if src_ty == dst_ty && src_ty == PtxType::F16 {
                    if let Some(rop) = round_ext {
                        let f32_v = self.f16_bits_to_f32(vs);
                        let r = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_EXT_INST,
                            &[self.ty_f32, r, self.glsl_ext_id, rop, f32_v],
                        );
                        self.f32_to_f16_bits(r)
                    } else {
                        vs
                    }
                } else if src_ty.is_float() && dst_ty.is_float() && dvc == svc {
                    if let Some(rop) = round_ext {
                        let spv_ty = self.spirv_type(dvc);
                        let r = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_EXT_INST,
                            &[spv_ty, r, self.glsl_ext_id, rop, vs],
                        );
                        r
                    } else {
                        vs
                    }
                } else if dvc == svc {
                    vs
                } else {
                    let src_val = if src_ty.is_float()
                        && !dst_ty.is_float()
                        && let Some(rop) = round_ext
                        && rop != GLSL_TRUNC
                    {
                        let spv_s = self.spirv_type(svc);
                        let r = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_EXT_INST,
                            &[spv_s, r, self.glsl_ext_id, rop, vs],
                        );
                        r
                    } else {
                        vs
                    };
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
                    push_inst(&mut self.fn_body, op, &[dst_spv, tmp, src_val]);
                    tmp
                };
                if inst.modifiers.iter().any(|m| m == ".sat")
                    && dst_ty.is_float()
                    && dst_ty != PtxType::F16
                {
                    let (z, one, spv_ty) = if dst_ty == PtxType::F64 {
                        (
                            self.const_f64(0.0),
                            self.const_f64(1.0),
                            self.spirv_type(ValClass::F64),
                        )
                    } else {
                        (self.const_f32(0.0), self.const_f32(1.0), self.ty_f32)
                    };
                    let c1 = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[spv_ty, c1, self.glsl_ext_id, GLSL_FMAX, res, z],
                    );
                    let c2 = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_EXT_INST,
                        &[spv_ty, c2, self.glsl_ext_id, GLSL_FMIN, c1, one],
                    );
                    res = c2;
                }
                if !dst_ty.is_float() && dst_ty.bit_width() < 32 {
                    res = self.normalize_sub32(res, dst_ty);
                }
                self.store_reg_typed(&dst, res, dvc, dst_ty.is_signed_int(), inst.line)?;
            }
            "atom" => {
                let ty = Self::inst_type(inst)?;
                if ty.is_float() || ty.bit_width() != 32 {
                    return Err(PtxError::UnsupportedInstruction {
                        line: inst.line,
                        opcode: format!("atom{}", inst.modifiers.concat()),
                    });
                }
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
                } else if inst.modifiers.iter().any(|m| m == ".and") {
                    OP_ATOMIC_AND
                } else if inst.modifiers.iter().any(|m| m == ".or") {
                    OP_ATOMIC_OR
                } else if inst.modifiers.iter().any(|m| m == ".xor") {
                    OP_ATOMIC_XOR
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
                let is_shared = inst.modifiers.iter().any(|m| m == ".shared")
                    || (!inst.modifiers.iter().any(|m| m == ".global")
                        && self.shared_byte_offsets.contains_key(base));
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
                let cmp_mod = inst
                    .modifiers
                    .iter()
                    .map(String::as_str)
                    .find(|m| {
                        matches!(
                            *m,
                            ".eq"
                                | ".ne"
                                | ".lt"
                                | ".le"
                                | ".gt"
                                | ".ge"
                                | ".equ"
                                | ".neu"
                                | ".ltu"
                                | ".leu"
                                | ".gtu"
                                | ".geu"
                                | ".num"
                                | ".nan"
                                | ".lo"
                                | ".ls"
                                | ".hi"
                                | ".hs"
                        )
                    })
                    .ok_or_else(|| PtxError::SemanticError {
                        msg: format!("setp missing comparison modifier at line {}", inst.line),
                    })?;
                let comb_mod = inst
                    .modifiers
                    .iter()
                    .map(String::as_str)
                    .find(|m| matches!(*m, ".and" | ".or" | ".xor"));
                let (dst_p, dst_q) = match inst.operands.first() {
                    Some(Operand::Reg(r)) => (Some(r.clone()), None),
                    Some(Operand::PairedDst { val, pred }) => (
                        if val == "_" { None } else { Some(val.clone()) },
                        if pred == "_" {
                            None
                        } else {
                            Some(pred.clone())
                        },
                    ),
                    _ => {
                        return Err(PtxError::SemanticError {
                            msg: format!(
                                "setp requires destination predicate at line {}",
                                inst.line
                            ),
                        });
                    }
                };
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
                let mut va = self.load_operand(a, vc, inst.line)?;
                let mut vb = self.load_operand(b, vc, inst.line)?;
                let raw_pred = if ty.is_float() {
                    if ty == PtxType::F16 {
                        va = self.f16_bits_to_f32(va);
                        vb = self.f16_bits_to_f32(vb);
                    }
                    match cmp_mod {
                        ".num" => {
                            let na = self.alloc_id();
                            let nb = self.alloc_id();
                            let p = self.alloc_id();
                            push_inst(
                                &mut self.fn_body,
                                OP_FORD_EQUAL,
                                &[self.ty_bool, na, va, va],
                            );
                            push_inst(
                                &mut self.fn_body,
                                OP_FORD_EQUAL,
                                &[self.ty_bool, nb, vb, vb],
                            );
                            push_inst(
                                &mut self.fn_body,
                                OP_LOGICAL_AND,
                                &[self.ty_bool, p, na, nb],
                            );
                            p
                        }
                        ".nan" => {
                            let na = self.alloc_id();
                            let nb = self.alloc_id();
                            let p = self.alloc_id();
                            push_inst(
                                &mut self.fn_body,
                                OP_FUNORD_NOT_EQUAL,
                                &[self.ty_bool, na, va, va],
                            );
                            push_inst(
                                &mut self.fn_body,
                                OP_FUNORD_NOT_EQUAL,
                                &[self.ty_bool, nb, vb, vb],
                            );
                            push_inst(&mut self.fn_body, OP_LOGICAL_OR, &[self.ty_bool, p, na, nb]);
                            p
                        }
                        _ => {
                            let op = match cmp_mod {
                                ".eq" => OP_FORD_EQUAL,
                                ".ne" => OP_FORD_NOT_EQUAL,
                                ".lt" => OP_FORD_LESS_THAN,
                                ".le" => OP_FORD_LESS_THAN_EQUAL,
                                ".gt" => OP_FORD_GREATER_THAN,
                                ".ge" => OP_FORD_GREATER_THAN_EQUAL,
                                ".equ" => OP_FUNORD_EQUAL,
                                ".neu" => OP_FUNORD_NOT_EQUAL,
                                ".ltu" => OP_FUNORD_LESS_THAN,
                                ".leu" => OP_FUNORD_LESS_THAN_EQUAL,
                                ".gtu" => OP_FUNORD_GREATER_THAN,
                                ".geu" => OP_FUNORD_GREATER_THAN_EQUAL,
                                _ => {
                                    return Err(PtxError::UnsupportedInstruction {
                                        line: inst.line,
                                        opcode: format!("setp{cmp_mod}"),
                                    });
                                }
                            };
                            let p = self.alloc_id();
                            push_inst(&mut self.fn_body, op, &[self.ty_bool, p, va, vb]);
                            p
                        }
                    }
                } else {
                    if !ty.is_float() && ty.bit_width() < 32 {
                        va = self.normalize_sub32(va, ty);
                        vb = self.normalize_sub32(vb, ty);
                    }
                    let op = match (cmp_mod, ty.is_signed_int()) {
                        (".eq", _) => OP_IEQUAL,
                        (".ne", _) => OP_INOT_EQUAL,
                        (".lt", true) => OP_SLESS_THAN,
                        (".le", true) => OP_SLESS_THAN_EQUAL,
                        (".gt", true) => OP_SGREATER_THAN,
                        (".ge", true) => OP_SGREATER_THAN_EQUAL,
                        (".lt" | ".lo", false) => OP_ULESS_THAN,
                        (".le" | ".ls", false) => OP_ULESS_THAN_EQUAL,
                        (".gt" | ".hi", false) => OP_UGREATER_THAN,
                        (".ge" | ".hs", false) => OP_UGREATER_THAN_EQUAL,
                        _ => {
                            return Err(PtxError::UnsupportedInstruction {
                                line: inst.line,
                                opcode: format!("setp{cmp_mod}"),
                            });
                        }
                    };
                    let p = self.alloc_id();
                    push_inst(&mut self.fn_body, op, &[self.ty_bool, p, va, vb]);
                    p
                };

                let (final_p, final_q) = if let Some(cm) = comb_mod {
                    let c_op = inst
                        .operands
                        .get(3)
                        .ok_or_else(|| PtxError::SemanticError {
                            msg: format!(
                                "setp{cm} missing 4th predicate operand at line {}",
                                inst.line
                            ),
                        })?;
                    let vc_pred = self.load_operand(c_op, ValClass::Bool, inst.line)?;
                    let cop = match cm {
                        ".and" => OP_LOGICAL_AND,
                        ".or" => OP_LOGICAL_OR,
                        _ => OP_LOGICAL_NOT_EQUAL,
                    };
                    let fp = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        cop,
                        &[self.ty_bool, fp, raw_pred, vc_pred],
                    );
                    let fq = if dst_q.is_some() {
                        let neg_raw = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_LOGICAL_NOT,
                            &[self.ty_bool, neg_raw, raw_pred],
                        );
                        let q_id = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            cop,
                            &[self.ty_bool, q_id, neg_raw, vc_pred],
                        );
                        Some(q_id)
                    } else {
                        None
                    };
                    (fp, fq)
                } else {
                    let fq = if dst_q.is_some() {
                        let q_id = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_LOGICAL_NOT,
                            &[self.ty_bool, q_id, raw_pred],
                        );
                        Some(q_id)
                    } else {
                        None
                    };
                    (raw_pred, fq)
                };

                if let Some(dp) = dst_p {
                    self.store_reg(&dp, final_p, ValClass::Bool, inst.line)?;
                }
                if let (Some(dq), Some(fq)) = (dst_q, final_q) {
                    self.store_reg(&dq, fq, ValClass::Bool, inst.line)?;
                }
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
                } else if inst.modifiers.iter().any(|m| m == ".red") {
                    let var_lds = self.var_lds.ok_or_else(|| PtxError::SemanticError {
                        msg: format!("internal missing LDS var for bar.red at line {}", inst.line),
                    })?;
                    let ptr_wg_u32 = self.ptr_wg_u32.ok_or_else(|| PtxError::SemanticError {
                        msg: "internal missing workgroup u32 pointer type".to_string(),
                    })?;
                    let red_byte_off =
                        self.bar_red_byte_offset
                            .ok_or_else(|| PtxError::SemanticError {
                                msg: format!(
                                    "internal missing bar.red LDS slot at line {}",
                                    inst.line
                                ),
                            })?;
                    let dst = Self::expect_dst_reg(inst)?.to_string();
                    let pred_op = inst
                        .operands
                        .get(2)
                        .ok_or_else(|| PtxError::SemanticError {
                            msg: format!("bar.red missing predicate operand at line {}", inst.line),
                        })?;
                    let vp = self.load_operand(pred_op, ValClass::Bool, inst.line)?;
                    let c0 = self.const_u32(0);
                    let c1 = self.const_u32(1);
                    let bit32 = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_SELECT,
                        &[self.ty_u32, bit32, vp, c1, c0],
                    );

                    let is_and = inst.modifiers.iter().any(|m| m == ".and");
                    let is_or = inst.modifiers.iter().any(|m| m == ".or");
                    let is_popc = inst.modifiers.iter().any(|m| m == ".popc");
                    if !is_and && !is_or && !is_popc {
                        return Err(PtxError::UnsupportedInstruction {
                            line: inst.line,
                            opcode: format!("bar{}", inst.modifiers.concat()),
                        });
                    }

                    let word_idx = self.const_u32(red_byte_off >> 2);
                    let word_ptr = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_ACCESS_CHAIN,
                        &[ptr_wg_u32, word_ptr, var_lds, word_idx],
                    );

                    let scope_wg = self.const_u32(SCOPE_WORKGROUP);
                    let sem_wg = self.const_u32(SEMANTICS_ACQ_REL_WORKGROUP);
                    push_inst(
                        &mut self.fn_body,
                        OP_CONTROL_BARRIER,
                        &[scope_wg, scope_wg, sem_wg],
                    );

                    // Thread (0, 0, 0) initializes the scratch word before reduction barrier.
                    let (lx, _) = self.load_special_reg("%tid.x", inst.line)?;
                    let (ly, _) = self.load_special_reg("%tid.y", inst.line)?;
                    let (lz, _) = self.load_special_reg("%tid.z", inst.line)?;
                    let lxy = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_OR,
                        &[self.ty_u32, lxy, lx, ly],
                    );
                    let lxyz = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_BITWISE_OR,
                        &[self.ty_u32, lxyz, lxy, lz],
                    );
                    let is_t0 = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_IEQUAL,
                        &[self.ty_bool, is_t0, lxyz, c0],
                    );

                    let init_then = self.alloc_id();
                    let init_merge = self.alloc_id();
                    push_inst(&mut self.fn_body, OP_SELECTION_MERGE, &[init_merge, 0]);
                    push_inst(
                        &mut self.fn_body,
                        OP_BRANCH_CONDITIONAL,
                        &[is_t0, init_then, init_merge],
                    );
                    push_inst(&mut self.fn_body, OP_LABEL, &[init_then]);
                    let init_val = if is_and { c1 } else { c0 };
                    push_inst(&mut self.fn_body, OP_STORE, &[word_ptr, init_val]);
                    push_inst(&mut self.fn_body, OP_BRANCH, &[init_merge]);
                    push_inst(&mut self.fn_body, OP_LABEL, &[init_merge]);

                    push_inst(
                        &mut self.fn_body,
                        OP_CONTROL_BARRIER,
                        &[scope_wg, scope_wg, sem_wg],
                    );

                    let atomic_op = if is_and {
                        OP_ATOMIC_AND
                    } else if is_or {
                        OP_ATOMIC_OR
                    } else {
                        OP_ATOMIC_IADD
                    };
                    let sem_none = self.const_u32(SEMANTICS_NONE);
                    let dummy = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        atomic_op,
                        &[self.ty_u32, dummy, word_ptr, scope_wg, sem_none, bit32],
                    );
                    push_inst(
                        &mut self.fn_body,
                        OP_CONTROL_BARRIER,
                        &[scope_wg, scope_wg, sem_wg],
                    );
                    let reduced = self.alloc_id();
                    push_inst(
                        &mut self.fn_body,
                        OP_LOAD,
                        &[self.ty_u32, reduced, word_ptr],
                    );

                    if is_popc {
                        self.store_reg(&dst, reduced, ValClass::U32, inst.line)?;
                    } else {
                        let bres = self.alloc_id();
                        push_inst(
                            &mut self.fn_body,
                            OP_INOT_EQUAL,
                            &[self.ty_bool, bres, reduced, c0],
                        );
                        self.store_reg(&dst, bres, ValClass::Bool, inst.line)?;
                    }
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
            "ret" | "exit" | "trap" => {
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

        let cfg = ControlFlowGraph::build(kernel)?;
        if cfg.is_irreducible {
            self.lower_cfg_state_machine(kernel)?;
        } else {
            self.lower_cfg_structured(&cfg)?;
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

/// Lowers a parsed PTX `KernelEntry` (with optional `PtxModule` context for `.global`/`.const`/
/// `.extern .shared` declarations) into a Khronos SPIR-V 1.5 compute shader binary specialized for `block_dim`.
pub fn lower_kernel_with_module_to_spirv(
    module: Option<&PtxModule>,
    kernel: &KernelEntry,
    block_dim: [u32; 3],
) -> PtxResult<CompiledSpirvKernel> {
    let global_layout = module.map(pack_module_globals).unwrap_or_default();
    let (builder, params, push_constant_size) =
        SpirvBuilder::new(module, &global_layout, kernel, block_dim)?;
    let shared_memory_bytes = builder.total_shared_bytes;
    let arg_abi = builder.arg_abi;
    let arg_buffer_size = builder.arg_buffer_size;
    let arg_buf_ptr_offset = builder.arg_buf_ptr_offset;
    let global_ptr_offset = builder.global_ptr_offset;
    let has_dynamic_shared = builder.has_dynamic_shared;
    let dynamic_shared_spec_id = builder.dynamic_shared_spec_id;
    let static_shared_bytes = builder.static_shared_bytes;
    let (global_data_size, global_init_data) = if global_ptr_offset.is_some() {
        (global_layout.total_bytes, global_layout.init_data)
    } else {
        (0, Vec::new())
    };
    let words = builder.finish(kernel)?;
    Ok(CompiledSpirvKernel {
        name: kernel.name.clone(),
        block_dim,
        push_constant_size,
        params,
        shared_memory_bytes,
        words,
        arg_abi,
        arg_buffer_size,
        arg_buf_ptr_offset,
        global_ptr_offset,
        global_data_size,
        global_init_data,
        has_dynamic_shared,
        dynamic_shared_spec_id,
        static_shared_bytes,
    })
}

/// Lowers a parsed PTX `KernelEntry` into a Khronos SPIR-V 1.5 compute shader
/// binary specialized for `block_dim`.
pub fn lower_kernel_to_spirv(
    kernel: &KernelEntry,
    block_dim: [u32; 3],
) -> PtxResult<CompiledSpirvKernel> {
    lower_kernel_with_module_to_spirv(None, kernel, block_dim)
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
    lower_kernel_with_module_to_spirv(Some(&module), kernel, block_dim)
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
