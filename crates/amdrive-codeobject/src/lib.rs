#![forbid(unsafe_code)]

//! Pure-Rust, zero-`unsafe` AMDGPU (`gfx803`) ELF64 code object parser,
//! `amdhsa::kernel_descriptor_t` decoder, User SGPR packer, and kernarg ABI builder.
//!
//! Verified against `llvm/llvm-project@2158560a`:
//! - `llvm/include/llvm/BinaryFormat/ELF.h` (`EM_AMDGPU = 224`, `ELFOSABI_AMDGPU_HSA = 64`,
//!   `EF_AMDGPU_MACH_AMDGCN_GFX803 = 0x2a`)
//! - `llvm/include/llvm/Support/AMDHSAKernelDescriptor.h` (64-byte `kernel_descriptor_t`)

pub mod descriptor;
pub mod elf;
pub mod kernarg;

pub use descriptor::{
    KERNEL_CODE_PROP_ENABLE_SGPR_DISPATCH_ID, KERNEL_CODE_PROP_ENABLE_SGPR_DISPATCH_PTR,
    KERNEL_CODE_PROP_ENABLE_SGPR_FLAT_SCRATCH_INIT,
    KERNEL_CODE_PROP_ENABLE_SGPR_KERNARG_SEGMENT_PTR,
    KERNEL_CODE_PROP_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER,
    KERNEL_CODE_PROP_ENABLE_SGPR_PRIVATE_SEGMENT_SIZE, KERNEL_CODE_PROP_ENABLE_SGPR_QUEUE_PTR,
    KernelDescriptor, UserSgprInputs,
};
pub use elf::{CodeObjectError, LoadedCodeObject, LoadedKernel, parse_gfx803_code_object};
pub use kernarg::{KernargField, KernargLayout, build_kernarg_buffer};
