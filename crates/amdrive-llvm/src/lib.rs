//! In-process LLVM AMDGPU (`amdgcn-amd-amdhsa`, `gfx803`) code generator and
//! AMDGPU ELF64 code object verifier.
//!
//! Dynamically binds to the host system's `libLLVM.so.21.1` (verified on Ubuntu
//! 26.04 with AMDGPU target, MC, AsmPrinter, AsmParser, and New Pass Manager).

pub mod elf;
mod ffi;

use amdrive_codeobject::{LoadedCodeObject, parse_gfx803_code_object};
use amdrive_ptx::{PtxType, compile_ptx_to_llvm_ir};
use std::collections::BTreeMap;
use std::fmt;

pub use elf::{
    AmdgpuElfInfo, EF_AMDGPU_MACH_AMDGCN_GFX803, ELFOSABI_AMDGPU_HSA, EM_AMDGPU,
    verify_amdgpu_gfx803_elf,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LlvmError {
    LibraryLoadFailed(String),
    MissingSymbol(String),
    IrParseFailed(String),
    TargetLookupFailed(String),
    CodegenFailed(String),
    InvalidElf(String),
    Ptx(String),
}

impl fmt::Display for LlvmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryLoadFailed(m) => write!(f, "failed to load libLLVM: {m}"),
            Self::MissingSymbol(s) => write!(f, "missing LLVM C API symbol `{s}`"),
            Self::IrParseFailed(m) => write!(f, "LLVM IR parse error: {m}"),
            Self::TargetLookupFailed(m) => write!(f, "LLVM AMDGPU target lookup failed: {m}"),
            Self::CodegenFailed(m) => write!(f, "LLVM gfx803 codegen failed: {m}"),
            Self::InvalidElf(m) => write!(f, "invalid AMDGPU ELF code object: {m}"),
            Self::Ptx(m) => write!(f, "PTX frontend error: {m}"),
        }
    }
}

impl std::error::Error for LlvmError {}

/// Compiles LLVM IR text for `amdgcn-amd-amdhsa` into real AMD Polaris (`gfx803`)
/// GCN 4.0 assembly text using `libLLVM.so.21.1` (`default<O2>`).
pub fn compile_llvm_ir_to_gfx803_asm(ir: &str) -> Result<String, LlvmError> {
    let bytes = ffi::emit_gfx803(ir, ffi::LLVM_ASSEMBLY_FILE)?;
    String::from_utf8(bytes)
        .map_err(|e| LlvmError::CodegenFailed(format!("non-UTF8 assembly output: {e}")))
}

/// Compiles LLVM IR text for `amdgcn-amd-amdhsa` into a real AMD Polaris (`gfx803`)
/// ELF64 code object and verifies its `EM_AMDGPU` / `EF_AMDGPU_MACH_AMDGCN_GFX803` header.
pub fn compile_llvm_ir_to_gfx803_object(ir: &str) -> Result<(Vec<u8>, AmdgpuElfInfo), LlvmError> {
    let bytes = ffi::emit_gfx803(ir, ffi::LLVM_OBJECT_FILE)?;
    let info = verify_amdgpu_gfx803_elf(&bytes)?;
    Ok((bytes, info))
}

/// Full end-to-end compilation: PTX source -> LLVM IR -> `-O2` -> verified AMD `gfx803`
/// ELF64 code object + parsed kernel descriptors + parameter layouts + GCN assembly.
#[derive(Clone, Debug)]
pub struct CompiledGfx803Module {
    pub kernel_names: Vec<String>,
    pub kernel_params: BTreeMap<String, Vec<(String, PtxType)>>,
    pub llvm_ir: String,
    pub gcn_asm: String,
    pub elf_object: Vec<u8>,
    pub elf_info: AmdgpuElfInfo,
    pub code_object: LoadedCodeObject,
}

pub fn compile_ptx_to_gfx803(ptx_source: &str) -> Result<CompiledGfx803Module, LlvmError> {
    let (module, llvm_ir) =
        compile_ptx_to_llvm_ir(ptx_source).map_err(|e| LlvmError::Ptx(e.to_string()))?;
    let gcn_asm = compile_llvm_ir_to_gfx803_asm(&llvm_ir)?;
    let (elf_object, elf_info) = compile_llvm_ir_to_gfx803_object(&llvm_ir)?;
    let code_object =
        parse_gfx803_code_object(&elf_object).map_err(|e| LlvmError::InvalidElf(e.to_string()))?;

    let mut kernel_names = Vec::with_capacity(module.kernels.len());
    let mut kernel_params = BTreeMap::new();
    for k in module.kernels {
        let params = k.params.into_iter().map(|p| (p.name, p.ty)).collect();
        kernel_params.insert(k.name.clone(), params);
        kernel_names.push(k.name);
    }

    Ok(CompiledGfx803Module {
        kernel_names,
        kernel_params,
        llvm_ir,
        gcn_asm,
        elf_object,
        elf_info,
        code_object,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use amdrive_codeobject::UserSgprInputs;
    use amdrive_core::GpuVa;

    const VECTOR_ADD_I32_PTX: &str = r#"
.version 7.0
.target sm_61
.address_size 64

.visible .entry vector_add_i32(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_out,
    .param .u32 param_n
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;

    ld.param.u64 %rd1, [param_a];
    ld.param.u64 %rd2, [param_b];
    ld.param.u64 %rd3, [param_out];
    ld.param.u32 %r1, [param_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_EXIT;

    cvta.to.global.u64 %rd4, %rd1;
    cvta.to.global.u64 %rd5, %rd2;
    cvta.to.global.u64 %rd6, %rd3;
    mul.wide.u32 %rd7, %r5, 4;
    add.s64 %rd8, %rd4, %rd7;
    add.s64 %rd9, %rd5, %rd7;
    ld.global.u32 %r6, [%rd8];
    ld.global.u32 %r7, [%rd9];
    add.s32 %r6, %r6, %r7;
    add.s64 %rd8, %rd6, %rd7;
    st.global.u32 [%rd8], %r6;

L_EXIT:
    ret;
}
"#;

    const VECTOR_ADD_F32_PTX: &str = r#"
.version 7.0
.target sm_61
.address_size 64

.visible .entry vector_add_f32(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_out,
    .param .u32 param_n
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .f32 %f<3>;
    .reg .u64 %rd<10>;

    ld.param.u64 %rd1, [param_a];
    ld.param.u64 %rd2, [param_b];
    ld.param.u64 %rd3, [param_out];
    ld.param.u32 %r1, [param_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_EXIT;

    cvta.to.global.u64 %rd4, %rd1;
    cvta.to.global.u64 %rd5, %rd2;
    cvta.to.global.u64 %rd6, %rd3;
    mul.wide.u32 %rd7, %r5, 4;
    add.s64 %rd8, %rd4, %rd7;
    add.s64 %rd9, %rd5, %rd7;
    ld.global.f32 %f1, [%rd8];
    ld.global.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    add.s64 %rd8, %rd6, %rd7;
    st.global.f32 [%rd8], %f1;

L_EXIT:
    ret;
}
"#;

    #[test]
    fn compiles_vector_add_i32_ptx_to_zero_scratch_gfx803_code_object() {
        let compiled = compile_ptx_to_gfx803(VECTOR_ADD_I32_PTX).expect("gfx803 codegen");
        assert_eq!(compiled.kernel_names, vec!["vector_add_i32"]);
        assert_eq!(compiled.elf_info.e_machine, EM_AMDGPU);
        assert_eq!(compiled.elf_info.os_abi, ELFOSABI_AMDGPU_HSA);
        assert_eq!(compiled.elf_info.mach_flag, EF_AMDGPU_MACH_AMDGCN_GFX803);
        assert!(compiled.gcn_asm.contains("s_endpgm"));
        assert!(compiled.gcn_asm.contains("flat_load_dword"));
        assert!(compiled.gcn_asm.contains("flat_store_dword"));
        assert!(compiled.gcn_asm.contains("v_add_u32"));

        let loaded = compiled
            .code_object
            .kernels
            .get("vector_add_i32")
            .expect("parsed kernel");
        assert!(loaded.code_size > 0);
        // -O2 SROA/mem2reg must promote all PTX virtual registers so zero scratch is required!
        assert_eq!(loaded.descriptor.private_segment_fixed_size, 0);
        assert_eq!(loaded.descriptor.compute_pgm_rsrc2 & 1, 0); // SCRATCH_EN == 0
        let sgprs = loaded.descriptor.pack_user_sgprs(UserSgprInputs {
            dispatch_ptr: GpuVa::new(0x1_0000_2000),
            queue_ptr: GpuVa::NULL,
            kernarg_ptr: GpuVa::new(0x1_0000_3000),
            dispatch_id: 1,
        });
        assert_eq!(
            sgprs.len() as u32,
            loaded.descriptor.declared_user_sgpr_count()
        );
    }

    #[test]
    fn compiles_vector_add_f32_ptx_to_zero_scratch_gfx803_code_object() {
        let compiled = compile_ptx_to_gfx803(VECTOR_ADD_F32_PTX).expect("gfx803 f32 codegen");
        assert_eq!(compiled.kernel_names, vec!["vector_add_f32"]);
        assert!(compiled.gcn_asm.contains("v_add_f32"));
        let loaded = compiled
            .code_object
            .kernels
            .get("vector_add_f32")
            .expect("parsed f32 kernel");
        assert_eq!(loaded.descriptor.private_segment_fixed_size, 0);
        assert_eq!(loaded.descriptor.compute_pgm_rsrc2 & 1, 0);
    }
}
