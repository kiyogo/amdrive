//! Zero-unsafe AMDGPU ELF64 code object header parser & verifier.
//!
//! Verified constants from `llvm/llvm-project@2158560a` (`ELF.h`):
//! - `EM_AMDGPU = 224` (`0xE0`)
//! - `ELFOSABI_AMDGPU_HSA = 64` (`0x40`)
//! - `EF_AMDGPU_MACH_AMDGCN_GFX803 = 0x2a`

use crate::LlvmError;
use amdrive_core::IsaTarget;

pub const EM_AMDGPU: u16 = 224;
pub const ELFOSABI_AMDGPU_HSA: u8 = 64;
pub const EF_AMDGPU_MACH_MASK: u32 = 0x0000_00FF;
pub const EF_AMDGPU_MACH_AMDGCN_GFX803: u32 = IsaTarget::Gfx803.elf_mach_flag();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmdgpuElfInfo {
    pub os_abi: u8,
    pub abi_version: u8,
    pub e_type: u16,
    pub e_machine: u16,
    pub e_flags: u32,
    pub mach_flag: u32,
    pub section_count: u16,
}

/// Validates that `bytes` is a 64-bit little-endian AMDGPU HSA ELF code object
/// targeting `gfx803` (`0x2a`).
pub fn verify_amdgpu_gfx803_elf(bytes: &[u8]) -> Result<AmdgpuElfInfo, LlvmError> {
    if bytes.len() < 64 {
        return Err(LlvmError::InvalidElf(format!(
            "buffer too short for ELF64 header ({} bytes)",
            bytes.len()
        )));
    }
    if &bytes[0..4] != b"\x7fELF" {
        return Err(LlvmError::InvalidElf("missing ELF magic".to_string()));
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err(LlvmError::InvalidElf(format!(
            "expected ELF64 little-endian (class=2, data=1), got class={}, data={}",
            bytes[4], bytes[5]
        )));
    }
    let os_abi = bytes[7];
    let abi_version = bytes[8];
    let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    let e_flags = u32::from_le_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]);
    let section_count = u16::from_le_bytes([bytes[60], bytes[61]]);
    let mach_flag = e_flags & EF_AMDGPU_MACH_MASK;

    if e_machine != EM_AMDGPU {
        return Err(LlvmError::InvalidElf(format!(
            "expected EM_AMDGPU ({EM_AMDGPU}), got {e_machine}"
        )));
    }
    if os_abi != ELFOSABI_AMDGPU_HSA {
        return Err(LlvmError::InvalidElf(format!(
            "expected ELFOSABI_AMDGPU_HSA ({ELFOSABI_AMDGPU_HSA}), got {os_abi}"
        )));
    }
    if mach_flag != EF_AMDGPU_MACH_AMDGCN_GFX803 {
        return Err(LlvmError::InvalidElf(format!(
            "expected EF_AMDGPU_MACH_AMDGCN_GFX803 (0x{EF_AMDGPU_MACH_AMDGCN_GFX803:x}), got 0x{mach_flag:x}"
        )));
    }

    Ok(AmdgpuElfInfo {
        os_abi,
        abi_version,
        e_type,
        e_machine,
        e_flags,
        mach_flag,
        section_count,
    })
}
