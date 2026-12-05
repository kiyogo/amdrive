#![forbid(unsafe_code)]

//! PTX compiler frontend and LLVM IR lowerer targeting AMD `amdgcn-amd-amdhsa` (`gfx803`).
//!
//! Pipeline:
//! `PTX Source -> Lexer -> Parser -> Typed AST -> Semantic Validator -> LLVM 21 AMDGPU IR`
//!
//! Explicitly rejects unsupported PTX instructions and raw NVIDIA CUBIN/SASS
//! binaries rather than silently skipping instructions.

pub mod ast;
pub mod cfg;
pub mod error;
pub mod fatbin;
pub mod lexer;
pub mod llvm_ir;
pub mod parser;
pub mod spirv;
pub mod zstd_dec;

pub use ast::{
    ExternFuncDecl, GlobalSpace, KernelEntry, KernelParam, PtxGlobal, PtxModule, PtxType,
    SharedDecl, Visibility,
};
pub use error::{PtxError, PtxResult};
pub use llvm_ir::lower_module_to_amdgpu_llvm_ir;
pub use parser::parse_ptx;
pub use spirv::{
    ArgAbi, CompiledSpirvKernel, ModuleGlobalLayout, SpirvParamField, compile_ptx_kernel_to_spirv,
    lower_kernel_to_spirv, lower_kernel_with_module_to_spirv, pack_module_globals,
};

/// Detects whether raw module bytes are an NVIDIA ELF/CUBIN or fatbin rather than PTX text.
pub fn validate_ptx_source(bytes: &[u8]) -> PtxResult<&str> {
    if bytes.starts_with(b"\x7fELF") {
        return Err(PtxError::UnsupportedCubinBinary);
    }
    if bytes.len() >= 4
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == 0xBA55_ED50
    {
        return Err(PtxError::UnsupportedCubinBinary);
    }
    let trimmed = match bytes.iter().position(|&b| b == 0) {
        Some(nul) => &bytes[..nul],
        None => bytes,
    };
    std::str::from_utf8(trimmed).map_err(|_| PtxError::InvalidUtf8)
}

/// Convenience entry point: validates, parses, semantically checks, and lowers
/// a PTX source string into LLVM 21 IR for `amdgcn-amd-amdhsa` (`gfx803`).
pub fn compile_ptx_to_llvm_ir(source: &str) -> PtxResult<(PtxModule, String)> {
    let module = parse_ptx(source)?;
    let ir = lower_module_to_amdgpu_llvm_ir(&module)?;
    Ok((module, ir))
}
