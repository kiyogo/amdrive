//! Structured errors for the PTX frontend and AMDGPU LLVM IR lowerer.

use std::fmt;

pub type PtxResult<T> = Result<T, PtxError>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtxError {
    InvalidUtf8,
    UnsupportedCubinBinary,
    LexError { line: usize, msg: String },
    ParseError { line: usize, msg: String },
    SemanticError { msg: String },
    UnsupportedInstruction { line: usize, opcode: String },
    UnsupportedWarpOperation { line: usize, opcode: String },
}

impl fmt::Display for PtxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUtf8 => f.write_str("PTX module input is not valid UTF-8 text"),
            Self::UnsupportedCubinBinary => {
                f.write_str("NVIDIA CUBIN/SASS binary input is not supported; supply PTX source")
            }
            Self::LexError { line, msg } => write!(f, "PTX lex error at line {line}: {msg}"),
            Self::ParseError { line, msg } => write!(f, "PTX parse error at line {line}: {msg}"),
            Self::SemanticError { msg } => write!(f, "PTX semantic error: {msg}"),
            Self::UnsupportedInstruction { line, opcode } => {
                write!(f, "unsupported PTX instruction `{opcode}` at line {line}")
            }
            Self::UnsupportedWarpOperation { line, opcode } => write!(
                f,
                "warp-32 PTX instruction `{opcode}` at line {line} is not yet lowered for AMD wavefront-64"
            ),
        }
    }
}

impl std::error::Error for PtxError {}
