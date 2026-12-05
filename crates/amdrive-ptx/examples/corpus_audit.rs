#![forbid(unsafe_code)]

//! Reproducible PTX corpus auditor for Phase IV §§3 & 10.
//!
//! Reads an ELF64 shared library (e.g. `libggml-cuda.so`, read-only) containing
//! `.nv_fatbin` `0xBA55ED50` containers OR standalone `.ptx` files, extracts PTX
//! via `amdrive_ptx::fatbin::extract_ptx_from_fatbin`, and runs:
//! - Gate A: `parse_ptx` (Lexer + Parser + Device Func Inlining)
//! - Gate B: `lower_module_to_amdgpu_llvm_ir` (Semantic + LLVM 21 AMDGPU IR)
//! - Gate C: `lower_kernel_to_spirv` for every `.entry` kernel (SPIR-V 1.5 RADV)
//!
//! Outputs one JSON object per module on stdout when `--json` is passed, or a
//! concise human-readable summary + error histogram.

use amdrive_ptx::fatbin::{FATBIN_MAGIC, extract_ptx_from_fatbin, fatbin_total_size};
use amdrive_ptx::{
    ArgAbi, GlobalSpace, lower_kernel_with_module_to_spirv, lower_module_to_amdgpu_llvm_ir,
    parse_ptx,
};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;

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

/// Minimal SHA-256 (FIPS 180-4) in pure safe Rust for reproducible module digests.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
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
    if strtab_hdr + 64 > elf.len() {
        return None;
    }
    let strtab_off = read_u64_le(elf, strtab_hdr + 24) as usize;
    let strtab_size = read_u64_le(elf, strtab_hdr + 32) as usize;
    if strtab_off + strtab_size > elf.len() {
        return None;
    }
    let strtab = &elf[strtab_off..strtab_off + strtab_size];

    for idx in 0..e_shnum {
        let sh = e_shoff + idx * e_shentsize;
        if sh + 64 > elf.len() {
            break;
        }
        let name_off = read_u32_le(elf, sh) as usize;
        if name_off >= strtab.len() {
            continue;
        }
        let end = strtab[name_off..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| name_off + p)
            .unwrap_or(strtab.len());
        if &strtab[name_off..end] == b".nv_fatbin" {
            let off = read_u64_le(elf, sh + 24) as usize;
            let sz = read_u64_le(elf, sh + 32) as usize;
            if off + sz <= elf.len() {
                return Some((off, sz));
            }
        }
    }
    None
}

fn extract_fatbins_from_elf(elf: &[u8]) -> Result<Vec<(String, String)>, String> {
    let (sec_off, sec_sz) =
        find_nv_fatbin_section(elf).ok_or_else(|| "no .nv_fatbin section in ELF".to_string())?;
    let sec = &elf[sec_off..sec_off + sec_sz];
    let mut pos = 0usize;
    let mut idx = 0usize;
    let mut modules = Vec::new();
    while pos + 16 <= sec.len() {
        let magic = read_u32_le(sec, pos);
        if magic != FATBIN_MAGIC {
            pos += 8;
            continue;
        }
        let total = fatbin_total_size(&sec[pos..pos + 16])
            .map_err(|e| format!("fatbin[{idx}] header error at +{pos}: {e}"))?;
        if pos + total > sec.len() {
            return Err(format!("fatbin[{idx}] truncated at +{pos}"));
        }
        let ptx = extract_ptx_from_fatbin(&sec[pos..pos + total])
            .map_err(|e| format!("fatbin[{idx}] extract error: {e}"))?;
        modules.push((format!("mod_{idx:03}"), ptx));
        idx += 1;
        let aligned = (total + 7) & !7;
        pos += aligned.max(16);
    }
    Ok(modules)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn normalize_error(e: &str) -> String {
    // Strip exact line numbers for grouping
    if let Some(pos) = e.find(" at line ") {
        let rest = &e[pos + 9..];
        let digits_end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        return format!("{} at line <N>{}", &e[..pos], &rest[digits_end..]);
    }
    e.to_string()
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "Usage: corpus_audit [--json] [--dump-errors N] <libggml-cuda.so | file.ptx ...>"
        );
        std::process::exit(2);
    }

    let mut json_mode = false;
    let mut dump_errors: usize = 20;
    let mut inputs = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_mode = true,
            "--dump-errors" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    dump_errors = v.parse().unwrap_or(20);
                }
            }
            path => inputs.push(path.to_string()),
        }
        i += 1;
    }

    let mut corpus: Vec<(String, String)> = Vec::new();
    for path in &inputs {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("ERROR reading {path}: {e}");
                std::process::exit(1);
            }
        };
        if bytes.starts_with(b"\x7fELF") {
            match extract_fatbins_from_elf(&bytes) {
                Ok(mods) => corpus.extend(mods),
                Err(e) => {
                    eprintln!("ERROR extracting fatbins from {path}: {e}");
                    std::process::exit(1);
                }
            }
        } else {
            let name = Path::new(path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(path)
                .to_string();
            let text = String::from_utf8_lossy(&bytes).into_owned();
            corpus.push((name, text));
        }
    }

    let total_mods = corpus.len();
    let mut parse_pass = 0usize;
    let mut llvm_pass = 0usize;
    let mut spirv_mod_pass = 0usize;
    let mut kernel_bearing_mods = 0usize;
    let mut total_kernels = 0usize;
    let mut spirv_kernels_pass = 0usize;
    let mut storage_arg_kernels = 0usize;
    let mut dyn_shared_kernels = 0usize;
    let mut global_ptr_kernels = 0usize;
    let mut opswitch_kernels = 0usize;
    let mut invalid_spirv_kernels = 0usize;
    let mut parse_errs: BTreeMap<String, usize> = BTreeMap::new();
    let mut llvm_errs: BTreeMap<String, usize> = BTreeMap::new();
    let mut spirv_errs: BTreeMap<String, usize> = BTreeMap::new();

    for (mod_id, ptx) in &corpus {
        let digest = sha256_hex(ptx.as_bytes());
        let ptx_bytes = ptx.len();
        let mut ptx_ver = String::new();
        let mut target = String::new();
        let mut n_funcs = 0usize;
        let mut n_kernels = 0usize;
        let mut n_globals = 0usize;
        let mut n_dyn_shared = 0usize;
        let mut n_extern_funcs = 0usize;
        let mut first_kernel = String::new();
        let mut parse_ok = false;
        let mut parse_err = String::new();
        let mut llvm_ok = false;
        let mut llvm_err = String::new();
        let mut spv_pass_k = 0usize;
        let mut spv_fail_k = 0usize;
        let mut spv_first_err = String::new();

        match parse_ptx(ptx) {
            Ok(module) => {
                parse_ok = true;
                parse_pass += 1;
                ptx_ver = format!("{}.{}", module.version_major, module.version_minor);
                target = module.target.clone();
                n_funcs = module.functions.len();
                n_kernels = module.kernels.len();
                n_globals = module
                    .globals
                    .iter()
                    .filter(|g| g.space != GlobalSpace::Shared)
                    .count();
                n_dyn_shared = module
                    .globals
                    .iter()
                    .filter(|g| g.space == GlobalSpace::Shared && g.is_extern)
                    .count();
                n_extern_funcs = module.extern_funcs.len();
                if let Some(fk) = module.kernels.first() {
                    first_kernel = fk.name.clone();
                }
                if n_kernels > 0 {
                    kernel_bearing_mods += 1;
                }
                total_kernels += n_kernels;

                match lower_module_to_amdgpu_llvm_ir(&module) {
                    Ok(_) => {
                        llvm_ok = true;
                        llvm_pass += 1;
                    }
                    Err(e) => {
                        llvm_err = e.to_string();
                        *llvm_errs.entry(normalize_error(&llvm_err)).or_insert(0) += 1;
                    }
                }

                for k in &module.kernels {
                    match lower_kernel_with_module_to_spirv(Some(&module), k, [64, 1, 1]) {
                        Ok(spv) => {
                            spv_pass_k += 1;
                            spirv_kernels_pass += 1;
                            if spv.arg_abi == ArgAbi::StorageBuffer {
                                storage_arg_kernels += 1;
                            }
                            if spv.has_dynamic_shared {
                                dyn_shared_kernels += 1;
                            }
                            if spv.global_ptr_offset.is_some() {
                                global_ptr_kernels += 1;
                            }
                            let mut has_switch = false;
                            let mut widx = 5usize;
                            let mut in_blk = false;
                            let mut prev_merge = false;
                            let mut bad_spv = false;
                            while widx < spv.words.len() {
                                let hdr = spv.words[widx];
                                let wc = (hdr >> 16) as usize;
                                let op = (hdr & 0xFFFF) as u16;
                                if wc == 0 || widx + wc > spv.words.len() {
                                    bad_spv = true;
                                    break;
                                }
                                if prev_merge && !matches!(op, 249..=251) {
                                    bad_spv = true;
                                }
                                prev_merge = matches!(op, 246 | 247);
                                match op {
                                    248 => {
                                        if in_blk {
                                            bad_spv = true;
                                        }
                                        in_blk = true;
                                    }
                                    249..=253 => {
                                        if !in_blk {
                                            bad_spv = true;
                                        }
                                        if op == 251 {
                                            has_switch = true;
                                        }
                                        in_blk = false;
                                    }
                                    _ => {}
                                }
                                widx += wc;
                            }
                            if in_blk || prev_merge {
                                bad_spv = true;
                            }
                            if bad_spv {
                                invalid_spirv_kernels += 1;
                            }
                            if has_switch {
                                opswitch_kernels += 1;
                            }
                        }
                        Err(e) => {
                            spv_fail_k += 1;
                            let es = e.to_string();
                            if spv_first_err.is_empty() {
                                spv_first_err = format!("{}: {es}", k.name);
                            }
                            *spirv_errs.entry(normalize_error(&es)).or_insert(0) += 1;
                        }
                    }
                }
                if spv_fail_k == 0 && n_kernels > 0 {
                    spirv_mod_pass += 1;
                }
            }
            Err(e) => {
                parse_err = e.to_string();
                *parse_errs.entry(normalize_error(&parse_err)).or_insert(0) += 1;
            }
        }

        if json_mode {
            println!(
                "{{\"id\":\"{}\",\"bytes\":{},\"sha256\":\"{}\",\"ptx_version\":\"{}\",\"target\":\"{}\",\"functions\":{},\"kernels\":{},\"globals\":{},\"dyn_shared\":{},\"extern_funcs\":{},\"first_kernel\":\"{}\",\"parse_pass\":{},\"parse_err\":\"{}\",\"llvm_pass\":{},\"llvm_err\":\"{}\",\"spirv_kernels_pass\":{},\"spirv_kernels_fail\":{},\"spirv_pass\":{},\"spirv_err\":\"{}\"}}",
                json_escape(mod_id),
                ptx_bytes,
                digest,
                json_escape(&ptx_ver),
                json_escape(&target),
                n_funcs,
                n_kernels,
                n_globals,
                n_dyn_shared,
                n_extern_funcs,
                json_escape(&first_kernel),
                parse_ok,
                json_escape(&parse_err),
                llvm_ok,
                json_escape(&llvm_err),
                spv_pass_k,
                spv_fail_k,
                parse_ok && spv_fail_k == 0 && n_kernels > 0,
                json_escape(&spv_first_err),
            );
        }
    }

    if !json_mode {
        println!("=== AMDRIVE PTX CORPUS AUDIT ===");
        println!("Total modules:        {total_mods}");
        println!("Kernel-bearing mods:  {kernel_bearing_mods}/{total_mods}");
        println!("Gate A PARSE_PASS:    {parse_pass}/{total_mods}");
        println!("Gate B LLVM_IR_PASS:  {llvm_pass}/{total_mods}");
        println!("Gate C SPIRV_MOD:     {spirv_mod_pass}/{total_mods}");
        println!("Gate C SPIRV_KERNELS: {spirv_kernels_pass}/{total_kernels}");
        println!("  StorageBuffer ABI:  {storage_arg_kernels}");
        println!("  Dynamic shared:     {dyn_shared_kernels}");
        println!("  Global base ptr:    {global_ptr_kernels}");
        println!("  OpSwitch state-mach:{opswitch_kernels}");
        println!("  Invalid SPIRV CFG:  {invalid_spirv_kernels}");

        let print_hist = |title: &str, map: &BTreeMap<String, usize>| {
            if map.is_empty() {
                return;
            }
            println!("\n--- {title} (top {dump_errors}) ---");
            let mut items: Vec<(&String, &usize)> = map.iter().collect();
            items.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            for (msg, cnt) in items.into_iter().take(dump_errors) {
                println!("  {cnt:5}x  {msg}");
            }
        };
        print_hist("Parse Errors", &parse_errs);
        print_hist("LLVM IR Errors", &llvm_errs);
        print_hist("SPIR-V Kernel Errors", &spirv_errs);
    }
}
