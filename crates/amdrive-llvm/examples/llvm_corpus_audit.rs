//! Reproducible Gate D (`libLLVM 21` -> `amdgcn-amd-amdhsa` `gfx803` ELF64) corpus verifier.
//!
//! Reads an ELF64 shared library containing `.nv_fatbin` containers (read-only) and runs
//! PTX parse -> LLVM IR -> `libLLVM.so.21` `-O2` `gfx803` ELF64 object emission & verification.

use amdrive_llvm::compile_llvm_ir_to_gfx803_object;
use amdrive_ptx::fatbin::{FATBIN_MAGIC, extract_ptx_from_fatbin, fatbin_total_size};
use amdrive_ptx::{lower_module_to_amdgpu_llvm_ir, parse_ptx};
use std::collections::BTreeMap;
use std::env;
use std::fs;

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn find_nv_fatbin_section(elf: &[u8]) -> Option<(usize, usize)> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return None;
    }
    let e_shoff = read_u64_le(elf, 40) as usize;
    let e_shentsize = usize::from(read_u16_le(elf, 58));
    let e_shnum = usize::from(read_u16_le(elf, 60));
    let e_shstrndx = usize::from(read_u16_le(elf, 62));
    if e_shentsize < 64 || e_shstrndx >= e_shnum {
        return None;
    }
    let strtab_hdr = e_shoff + e_shstrndx * e_shentsize;
    let strtab_off = read_u64_le(elf, strtab_hdr + 24) as usize;
    let strtab_sz = read_u64_le(elf, strtab_hdr + 32) as usize;
    let strtab = elf.get(strtab_off..strtab_off + strtab_sz)?;
    for s in 0..e_shnum {
        let sh = e_shoff + s * e_shentsize;
        let name_off = read_u32_le(elf, sh) as usize;
        if name_off < strtab.len() {
            let nul = strtab[name_off..]
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(strtab.len() - name_off);
            if &strtab[name_off..name_off + nul] == b".nv_fatbin" {
                let off = read_u64_le(elf, sh + 24) as usize;
                let sz = read_u64_le(elf, sh + 32) as usize;
                return Some((off, sz));
            }
        }
    }
    None
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: llvm_corpus_audit [--json] [--limit N] <libggml-cuda.so>");
        std::process::exit(2);
    }
    let mut json_mode = false;
    let mut limit = usize::MAX;
    let mut path = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_mode = true,
            "--limit" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    limit = v.parse().unwrap_or(usize::MAX);
                }
            }
            p => path = Some(p.to_string()),
        }
        i += 1;
    }
    let path = path.unwrap_or_else(|| std::process::exit(2));
    let elf = fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let (sec_off, sec_sz) = find_nv_fatbin_section(&elf).expect("no .nv_fatbin");
    let sec = &elf[sec_off..sec_off + sec_sz];

    let mut pos = 0usize;
    let mut idx = 0usize;
    let mut total = 0usize;
    let mut ir_pass = 0usize;
    let mut elf_pass = 0usize;
    let mut errs: BTreeMap<String, usize> = BTreeMap::new();

    while pos + 16 <= sec.len() && total < limit {
        if read_u32_le(sec, pos) != FATBIN_MAGIC {
            pos += 8;
            continue;
        }
        let sz = fatbin_total_size(&sec[pos..pos + 16]).expect("fatbin hdr");
        let ptx = extract_ptx_from_fatbin(&sec[pos..pos + sz]).expect("extract ptx");
        let mod_id = format!("mod_{idx:03}");
        total += 1;
        idx += 1;
        pos += ((sz + 7) & !7).max(16);

        let Ok(module) = parse_ptx(&ptx) else {
            continue;
        };
        let ir = match lower_module_to_amdgpu_llvm_ir(&module) {
            Ok(ir) => {
                ir_pass += 1;
                ir
            }
            Err(_) => {
                if json_mode {
                    println!(
                        "{{\"id\":\"{mod_id}\",\"llvm_elf_pass\":false,\"err\":\"no_kernels_or_ir_err\"}}"
                    );
                }
                continue;
            }
        };
        match compile_llvm_ir_to_gfx803_object(&ir) {
            Ok((obj, _)) => {
                elf_pass += 1;
                if json_mode {
                    println!(
                        "{{\"id\":\"{mod_id}\",\"llvm_elf_pass\":true,\"elf_bytes\":{}}}",
                        obj.len()
                    );
                }
            }
            Err(e) => {
                let es = e.to_string();
                let first_line = es.lines().next().unwrap_or(&es).to_string();
                *errs.entry(first_line.clone()).or_insert(0) += 1;
                if json_mode {
                    println!(
                        "{{\"id\":\"{mod_id}\",\"llvm_elf_pass\":false,\"err\":\"{}\"}}",
                        first_line.replace('"', "\\\"")
                    );
                }
            }
        }
    }

    if !json_mode {
        println!("=== AMDRIVE LLVM-21 GFX803 CORPUS AUDIT ===");
        println!("Modules checked: {total}");
        println!("LLVM IR pass:    {ir_pass}/{total}");
        println!("LLVM ELF64 pass: {elf_pass}/{total}");
        if !errs.is_empty() {
            println!("--- Top LLVM Codegen Errors ---");
            for (k, v) in errs {
                println!("  {v:4}x  {k}");
            }
        }
    }
}
