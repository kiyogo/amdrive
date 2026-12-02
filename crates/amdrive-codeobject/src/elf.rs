//! Zero-`unsafe` ELF64 AMDGPU (`gfx803`) object parser.
//!
//! Extracts `.text` GCN 4.0 machine code and `.rodata` `<kernel>.kd` descriptors
//! directly from LLVM 21 emitted relocatable ELF64 objects while rejecting any
//! unexpected `.text` relocations or unsupported ISA targets.

use crate::descriptor::{KERNEL_DESCRIPTOR_SIZE, KernelDescriptor};
use amdrive_core::IsaTarget;
use std::collections::BTreeMap;
use std::fmt;

const EM_AMDGPU: u16 = 224;
const ELFOSABI_AMDGPU_HSA: u8 = 64;
const EF_AMDGPU_MACH_MASK: u32 = 0x0000_00FF;
const EF_AMDGPU_MACH_GFX803: u32 = IsaTarget::Gfx803.elf_mach_flag();

const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodeObjectError {
    InvalidElf(String),
    UnsupportedRelocation(String),
    MissingSection(&'static str),
    MissingKernelDescriptor(String),
}

impl fmt::Display for CodeObjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidElf(m) => write!(f, "invalid AMDGPU ELF64: {m}"),
            Self::UnsupportedRelocation(m) => write!(f, "unsupported ELF relocation: {m}"),
            Self::MissingSection(s) => write!(f, "missing required ELF section `{s}`"),
            Self::MissingKernelDescriptor(k) => {
                write!(f, "missing AMDHSA kernel descriptor `{k}.kd` in .rodata")
            }
        }
    }
}

impl std::error::Error for CodeObjectError {}

#[derive(Clone, Debug)]
pub struct LoadedKernel {
    pub name: String,
    pub text_offset: usize,
    pub code_size: usize,
    pub descriptor: KernelDescriptor,
}

#[derive(Clone, Debug)]
pub struct LoadedCodeObject {
    pub text_bytes: Vec<u8>,
    pub kernels: BTreeMap<String, LoadedKernel>,
}

struct SectionHeader {
    name: String,
    sh_type: u32,
    sh_offset: usize,
    sh_size: usize,
    sh_link: u32,
    sh_info: u32,
    sh_entsize: usize,
}

fn read_u16(b: &[u8], off: usize) -> Result<u16, CodeObjectError> {
    let s = b
        .get(off..off + 2)
        .ok_or_else(|| CodeObjectError::InvalidElf(format!("truncated u16 at 0x{off:x}")))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(b: &[u8], off: usize) -> Result<u32, CodeObjectError> {
    let s = b
        .get(off..off + 4)
        .ok_or_else(|| CodeObjectError::InvalidElf(format!("truncated u32 at 0x{off:x}")))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(b: &[u8], off: usize) -> Result<u64, CodeObjectError> {
    let s = b
        .get(off..off + 8)
        .ok_or_else(|| CodeObjectError::InvalidElf(format!("truncated u64 at 0x{off:x}")))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_cstr(strtab: &[u8], off: usize) -> String {
    let Some(tail) = strtab.get(off..) else {
        return String::new();
    };
    let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
    String::from_utf8_lossy(&tail[..end]).into_owned()
}

/// Parses an AMDGPU `gfx803` ELF64 object emitted by `amdrive-llvm`.
pub fn parse_gfx803_code_object(bytes: &[u8]) -> Result<LoadedCodeObject, CodeObjectError> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" {
        return Err(CodeObjectError::InvalidElf(
            "missing ELF64 header".to_string(),
        ));
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err(CodeObjectError::InvalidElf(
            "expected ELF64 little-endian".to_string(),
        ));
    }
    if bytes[7] != ELFOSABI_AMDGPU_HSA {
        return Err(CodeObjectError::InvalidElf(format!(
            "expected ELFOSABI_AMDGPU_HSA (64), got {}",
            bytes[7]
        )));
    }
    let e_machine = read_u16(bytes, 18)?;
    if e_machine != EM_AMDGPU {
        return Err(CodeObjectError::InvalidElf(format!(
            "expected EM_AMDGPU (224), got {e_machine}"
        )));
    }
    let e_flags = read_u32(bytes, 48)?;
    if (e_flags & EF_AMDGPU_MACH_MASK) != EF_AMDGPU_MACH_GFX803 {
        return Err(CodeObjectError::InvalidElf(format!(
            "expected gfx803 (0x{EF_AMDGPU_MACH_GFX803:x}), got 0x{:x}",
            e_flags & EF_AMDGPU_MACH_MASK
        )));
    }

    let e_shoff = read_u64(bytes, 40)? as usize;
    let e_shentsize = read_u16(bytes, 58)? as usize;
    let e_shnum = read_u16(bytes, 60)? as usize;
    let e_shstrndx = read_u16(bytes, 62)? as usize;

    if e_shentsize < 64 || e_shnum == 0 || e_shstrndx >= e_shnum {
        return Err(CodeObjectError::InvalidElf(
            "invalid section header table".to_string(),
        ));
    }

    let shstr_hdr_off = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = read_u64(bytes, shstr_hdr_off + 24)? as usize;
    let shstr_size = read_u64(bytes, shstr_hdr_off + 32)? as usize;
    let shstrtab = bytes
        .get(shstr_off..shstr_off + shstr_size)
        .ok_or_else(|| CodeObjectError::InvalidElf("truncated .shstrtab".to_string()))?;

    let mut sections = Vec::with_capacity(e_shnum);
    for idx in 0..e_shnum {
        let base = e_shoff + idx * e_shentsize;
        let name_off = read_u32(bytes, base)? as usize;
        sections.push(SectionHeader {
            name: read_cstr(shstrtab, name_off),
            sh_type: read_u32(bytes, base + 4)?,
            sh_offset: read_u64(bytes, base + 24)? as usize,
            sh_size: read_u64(bytes, base + 32)? as usize,
            sh_link: read_u32(bytes, base + 40)?,
            sh_info: read_u32(bytes, base + 44)?,
            sh_entsize: read_u64(bytes, base + 56)? as usize,
        });
    }

    let text_idx = sections
        .iter()
        .position(|s| s.name == ".text")
        .ok_or(CodeObjectError::MissingSection(".text"))?;
    let rodata_idx = sections
        .iter()
        .position(|s| s.name == ".rodata")
        .ok_or(CodeObjectError::MissingSection(".rodata"))?;
    let symtab_idx = sections
        .iter()
        .position(|s| s.sh_type == SHT_SYMTAB)
        .ok_or(CodeObjectError::MissingSection(".symtab"))?;

    // Reject any unresolved relocations targeting `.text` (code must be self-contained).
    for sec in &sections {
        if sec.sh_type == SHT_RELA && sec.sh_info as usize == text_idx && sec.sh_size > 0 {
            return Err(CodeObjectError::UnsupportedRelocation(format!(
                "section `{}` contains {} bytes of unrelocated .text fixups",
                sec.name, sec.sh_size
            )));
        }
    }

    let text_sec = &sections[text_idx];
    let rodata_sec = &sections[rodata_idx];
    let symtab_sec = &sections[symtab_idx];
    let strtab_sec = sections
        .get(symtab_sec.sh_link as usize)
        .ok_or(CodeObjectError::MissingSection(".strtab"))?;

    let text_bytes = bytes
        .get(text_sec.sh_offset..text_sec.sh_offset + text_sec.sh_size)
        .ok_or_else(|| CodeObjectError::InvalidElf("truncated .text".to_string()))?
        .to_vec();
    let rodata_bytes = bytes
        .get(rodata_sec.sh_offset..rodata_sec.sh_offset + rodata_sec.sh_size)
        .ok_or_else(|| CodeObjectError::InvalidElf("truncated .rodata".to_string()))?;
    let symtab_bytes = bytes
        .get(symtab_sec.sh_offset..symtab_sec.sh_offset + symtab_sec.sh_size)
        .ok_or_else(|| CodeObjectError::InvalidElf("truncated .symtab".to_string()))?;
    let strtab_bytes = bytes
        .get(strtab_sec.sh_offset..strtab_sec.sh_offset + strtab_sec.sh_size)
        .ok_or_else(|| CodeObjectError::InvalidElf("truncated .strtab".to_string()))?;

    let entsize = symtab_sec.sh_entsize.max(24);
    let sym_count = symtab_bytes.len() / entsize;

    let mut funcs: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut descriptors: BTreeMap<String, KernelDescriptor> = BTreeMap::new();

    for i in 0..sym_count {
        let base = i * entsize;
        let st_name = read_u32(symtab_bytes, base)? as usize;
        let st_info = symtab_bytes[base + 4];
        let st_type = st_info & 0x0f;
        let st_shndx = read_u16(symtab_bytes, base + 6)? as usize;
        let st_value = read_u64(symtab_bytes, base + 8)? as usize;
        let st_size = read_u64(symtab_bytes, base + 16)? as usize;
        let name = read_cstr(strtab_bytes, st_name);

        if st_type == STT_FUNC && st_shndx == text_idx && !name.is_empty() {
            if st_value + st_size > text_bytes.len() {
                return Err(CodeObjectError::InvalidElf(format!(
                    "function `{name}` exceeds .text bounds"
                )));
            }
            funcs.insert(name, (st_value, st_size));
        } else if st_type == STT_OBJECT
            && st_shndx == rodata_idx
            && let Some(kname) = name.strip_suffix(".kd")
        {
            let slice = rodata_bytes
                .get(st_value..st_value + KERNEL_DESCRIPTOR_SIZE)
                .ok_or_else(|| {
                    CodeObjectError::InvalidElf(format!("descriptor `{name}` out of .rodata"))
                })?;
            let kd = KernelDescriptor::parse(slice).ok_or_else(|| {
                CodeObjectError::InvalidElf(format!("invalid descriptor `{name}`"))
            })?;
            descriptors.insert(kname.to_string(), kd);
        }
    }

    let mut kernels = BTreeMap::new();
    for (name, (text_offset, code_size)) in funcs {
        let descriptor = *descriptors
            .get(&name)
            .ok_or_else(|| CodeObjectError::MissingKernelDescriptor(name.clone()))?;
        kernels.insert(
            name.clone(),
            LoadedKernel {
                name,
                text_offset,
                code_size,
                descriptor,
            },
        );
    }

    if kernels.is_empty() {
        return Err(CodeObjectError::InvalidElf(
            "ELF contains no global AMDHSA kernel functions".to_string(),
        ));
    }

    Ok(LoadedCodeObject {
        text_bytes,
        kernels,
    })
}
