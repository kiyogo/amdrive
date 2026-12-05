//! Typed PTX Abstract Syntax Tree.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxType {
    Pred,
    U8,
    S8,
    B8,
    U16,
    S16,
    B16,
    F16,
    U32,
    S32,
    B32,
    U64,
    S64,
    B64,
    F32,
    F64,
}

impl PtxType {
    pub fn from_directive(s: &str) -> Option<Self> {
        match s {
            ".pred" => Some(Self::Pred),
            ".u8" => Some(Self::U8),
            ".s8" => Some(Self::S8),
            ".b8" => Some(Self::B8),
            ".u16" => Some(Self::U16),
            ".s16" => Some(Self::S16),
            ".b16" => Some(Self::B16),
            ".f16" => Some(Self::F16),
            ".u32" => Some(Self::U32),
            ".s32" => Some(Self::S32),
            ".b32" => Some(Self::B32),
            ".u64" => Some(Self::U64),
            ".s64" => Some(Self::S64),
            ".b64" => Some(Self::B64),
            ".f32" => Some(Self::F32),
            ".f64" => Some(Self::F64),
            _ => None,
        }
    }

    pub fn llvm_type(self) -> &'static str {
        match self {
            Self::Pred => "i1",
            Self::U8 | Self::S8 | Self::B8 => "i8",
            Self::U16 | Self::S16 | Self::B16 => "i16",
            Self::F16 => "half",
            Self::U32 | Self::S32 | Self::B32 => "i32",
            Self::U64 | Self::S64 | Self::B64 => "i64",
            Self::F32 => "float",
            Self::F64 => "double",
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }

    pub fn is_signed_int(self) -> bool {
        matches!(self, Self::S8 | Self::S16 | Self::S32 | Self::S64)
    }

    pub fn bit_width(self) -> u32 {
        match self {
            Self::Pred => 1,
            Self::U8 | Self::S8 | Self::B8 => 8,
            Self::U16 | Self::S16 | Self::B16 | Self::F16 => 16,
            Self::U32 | Self::S32 | Self::B32 | Self::F32 => 32,
            Self::U64 | Self::S64 | Self::B64 | Self::F64 => 64,
        }
    }

    pub fn byte_size(self) -> u32 {
        (self.bit_width() / 8).max(1)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelParam {
    pub ty: PtxType,
    pub name: String,
    pub align: u32,
    pub array_len: Option<u32>,
}

impl KernelParam {
    /// Total parameter size in bytes (`ty.byte_size() * array_len.unwrap_or(1)`).
    pub fn total_bytes(&self) -> u32 {
        self.ty
            .byte_size()
            .saturating_mul(self.array_len.unwrap_or(1))
    }

    /// Effective ABI alignment in bytes (at least `ty.byte_size()`, power of two).
    pub fn effective_align(&self) -> u32 {
        self.align.max(self.ty.byte_size()).max(1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GlobalSpace {
    Global,
    Const,
    Shared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Visibility {
    Default,
    Visible,
    Extern,
    Weak,
}

/// Module-scope `.global`, `.const`, or `.shared` variable declaration (including
/// initialized lookup tables and unsized `.extern .shared` dynamic shared memory).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxGlobal {
    pub name: String,
    pub space: GlobalSpace,
    pub visibility: Visibility,
    pub align: u32,
    pub ty: PtxType,
    /// Element count for sized arrays (`Some(n)`), scalar (`Some(1)`), or unsized `[]` (`None`).
    pub elem_count: Option<u32>,
    /// Total allocated byte size (0 for unsized `.extern .shared []`).
    pub byte_size: u32,
    /// Exact little-endian initializer bytes (length == `byte_size` for initialized/zero-init
    /// `.global`/`.const`; empty for `.extern` or `.shared`).
    pub init_bytes: Vec<u8>,
    pub is_extern: bool,
}

/// External function signature declaration (e.g. `.extern .func (.param .b32 ...) vprintf(...)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternFuncDecl {
    pub name: String,
    pub ret_params: Vec<KernelParam>,
    pub params: Vec<KernelParam>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamDecl {
    pub align: u32,
    pub ty: PtxType,
    pub name: String,
    pub count: u32,
}

impl ParamDecl {
    pub fn total_bytes(&self) -> u32 {
        self.count.saturating_mul(self.ty.byte_size())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegDecl {
    pub ty: PtxType,
    pub prefix: String,
    pub count: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedDecl {
    pub align: u32,
    pub ty: PtxType,
    pub name: String,
    pub count: u32,
}

impl SharedDecl {
    pub fn total_bytes(&self) -> u32 {
        self.count.saturating_mul(self.ty.byte_size())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalDecl {
    pub align: u32,
    pub ty: PtxType,
    pub name: String,
    pub count: u32,
}

impl LocalDecl {
    pub fn total_bytes(&self) -> u32 {
        self.count.saturating_mul(self.ty.byte_size())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuardPred {
    pub negated: bool,
    pub reg: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Operand {
    Reg(String),
    SpecialReg(String),
    Symbol(String),
    Address { base: String, offset: i64 },
    Vector(Vec<Operand>),
    PairedDst { val: String, pred: String },
    NegPred(Box<Operand>),
    IntLit(i64),
    FloatLit(f64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Instruction {
    pub line: usize,
    pub guard: Option<GuardPred>,
    pub opcode: String,
    pub modifiers: Vec<String>,
    pub operands: Vec<Operand>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CallStmt {
    pub line: usize,
    pub guard: Option<GuardPred>,
    pub ret_regs: Vec<String>,
    pub callee: String,
    pub args: Vec<Operand>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Statement {
    RegDecl(RegDecl),
    SharedDecl(SharedDecl),
    LocalDecl(LocalDecl),
    ParamDecl(ParamDecl),
    Label(String),
    Inst(Instruction),
    Call(CallStmt),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceFunc {
    pub name: String,
    pub ret_params: Vec<KernelParam>,
    pub params: Vec<KernelParam>,
    pub body: Vec<Statement>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KernelEntry {
    pub name: String,
    pub params: Vec<KernelParam>,
    pub body: Vec<Statement>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PtxModule {
    pub version_major: u32,
    pub version_minor: u32,
    pub target: String,
    pub address_size: u32,
    pub globals: Vec<PtxGlobal>,
    pub extern_funcs: Vec<ExternFuncDecl>,
    pub functions: Vec<DeviceFunc>,
    pub kernels: Vec<KernelEntry>,
}
