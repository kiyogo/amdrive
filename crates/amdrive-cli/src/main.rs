#![forbid(unsafe_code)]

//! `amdrive` CLI — environment diagnostics, live read-only GPU inspection,
//! strict/numerical differential comparison, and safe offline test orchestration.

use amdrive_core::PciId;
use amdrive_polaris::pci::classify_polaris10;
use amdrive_validation::{
    GoldenStore, NumericalConfig, compare_f32_numerical, compare_strict, format_strict_report,
};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let json_mode = args.iter().any(|a| a == "--json");
    match args[0].as_str() {
        "doctor" => cmd_doctor(json_mode),
        "info" => cmd_info(json_mode),
        "compare" => cmd_compare(&args[1..], json_mode),
        "test" => cmd_test(&args[1..]),
        "status" => cmd_status(),
        "report" => cmd_report(),
        other => {
            eprintln!("error: unknown subcommand `{other}`");
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    println!(
        "amdrive — Native Rust AMD GPU Driver & CUDA Compatibility CLI\n\n\
         USAGE:\n\
         \x20 amdrive doctor [--json]                         Check host toolchain, GPU nodes, LLVM, and runtimes\n\
         \x20 amdrive info [--json]                           Inspect AMD Polaris GPU hardware via read-only sysfs\n\
         \x20 amdrive compare --strict <test> [--artifacts <dir>] [--json]\n\
         \x20 amdrive compare --numerical <test> [--artifacts <dir>] [--json]\n\
         \x20 amdrive test --offline                          Run cargo fmt, clippy, and unit test gates\n\
         \x20 amdrive test --hardware                         Refused unless AMDRIVE_ISOLATED_HW_APPROVED=1\n\
         \x20 amdrive status                                  Print current STATUS.md summary\n\
         \x20 amdrive report                                  List recorded reports and golden artifacts"
    );
}

#[derive(Debug)]
struct GpuSysfsInfo {
    card: String,
    vendor_id: u16,
    device_id: u16,
    revision_id: u8,
    subsystem_vendor: u16,
    subsystem_device: u16,
    vram_total: u64,
    vis_vram_total: u64,
    gtt_total: u64,
    vbios: String,
    driver: String,
    polaris10_match: bool,
}

fn read_hex_u16(path: &Path) -> Option<u16> {
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim().trim_start_matches("0x");
    u16::from_str_radix(trimmed, 16).ok()
}

fn read_hex_u8(path: &Path) -> Option<u8> {
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim().trim_start_matches("0x");
    u8::from_str_radix(trimmed, 16).ok()
}

fn read_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn probe_amd_gpus() -> Vec<GpuSysfsInfo> {
    let mut gpus = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return gpus;
    };
    let mut names: Vec<String> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("card") && !n.contains('-'))
        .collect();
    names.sort();

    for card in names {
        let dev = Path::new("/sys/class/drm").join(&card).join("device");
        let Some(vendor_id) = read_hex_u16(&dev.join("vendor")) else {
            continue;
        };
        let Some(device_id) = read_hex_u16(&dev.join("device")) else {
            continue;
        };
        let revision_id = read_hex_u8(&dev.join("revision")).unwrap_or(0);
        let subsystem_vendor = read_hex_u16(&dev.join("subsystem_vendor")).unwrap_or(0);
        let subsystem_device = read_hex_u16(&dev.join("subsystem_device")).unwrap_or(0);
        let vram_total = read_u64(&dev.join("mem_info_vram_total")).unwrap_or(0);
        let vis_vram_total = read_u64(&dev.join("mem_info_vis_vram_total")).unwrap_or(0);
        let gtt_total = read_u64(&dev.join("mem_info_gtt_total")).unwrap_or(0);
        let vbios = fs::read_to_string(dev.join("vbios_version"))
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        let driver = fs::read_link(dev.join("driver"))
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "none".to_string());

        let pci = PciId {
            vendor_id,
            device_id,
            revision_id,
            subsystem_vendor_id: subsystem_vendor,
            subsystem_device_id: subsystem_device,
        };
        gpus.push(GpuSysfsInfo {
            card,
            vendor_id,
            device_id,
            revision_id,
            subsystem_vendor,
            subsystem_device,
            vram_total,
            vis_vram_total,
            gtt_total,
            vbios,
            driver,
            polaris10_match: classify_polaris10(pci).is_some(),
        });
    }
    gpus
}

fn tool_exists(name: &str) -> bool {
    Command::new("which")
        .arg(name)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn cmd_doctor(json_mode: bool) -> ExitCode {
    let gpus = probe_amd_gpus();
    let has_render = Path::new("/dev/dri/renderD128").exists();
    let has_kfd = Path::new("/dev/kfd").exists();
    let has_libllvm = Path::new("/usr/lib/x86_64-linux-gnu/libLLVM.so.21.1").exists();
    let has_radv = Path::new("/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so").exists();
    let has_opencl_icd = fs::read_dir("/etc/OpenCL/vendors")
        .map(|mut d| d.next().is_some())
        .unwrap_or(false);
    let has_rustc = tool_exists("rustc");
    let has_cargo = tool_exists("cargo");
    let has_qemu = tool_exists("qemu-system-x86_64");
    let has_rea = tool_exists("rea");
    let has_ghidra = env::var("GHIDRA_INSTALL_DIR").is_ok();

    if json_mode {
        println!(
            "{{\n  \"gpu_count\": {},\n  \"polaris10_detected\": {},\n  \"drm_render_node\": {},\n  \"kfd_node\": {},\n  \"libllvm_21\": {},\n  \"vulkan_radv\": {},\n  \"opencl_icd\": {},\n  \"rustc\": {},\n  \"cargo\": {},\n  \"qemu\": {},\n  \"rea\": {},\n  \"ghidra_configured\": {}\n}}",
            gpus.len(),
            gpus.iter().any(|g| g.polaris10_match),
            has_render,
            has_kfd,
            has_libllvm,
            has_radv,
            has_opencl_icd,
            has_rustc,
            has_cargo,
            has_qemu,
            has_rea,
            has_ghidra
        );
    } else {
        println!("amdrive doctor (read-only host inspection)");
        println!("  DRM GPUs detected      : {}", gpus.len());
        println!(
            "  Polaris10 (gfx803)     : {}",
            gpus.iter().any(|g| g.polaris10_match)
        );
        println!("  /dev/dri/renderD128    : {has_render}");
        println!("  /dev/kfd               : {has_kfd}");
        println!("  libLLVM.so.21.1        : {has_libllvm}");
        println!("  Mesa RADV Vulkan       : {has_radv}");
        println!("  OpenCL ICD registered  : {has_opencl_icd}");
        println!("  rustc / cargo          : {has_rustc} / {has_cargo}");
        println!("  qemu-system-x86_64     : {has_qemu}");
        println!("  rea CLI                : {has_rea}");
        println!("  GHIDRA_INSTALL_DIR     : {has_ghidra}");
    }
    ExitCode::SUCCESS
}

fn cmd_info(json_mode: bool) -> ExitCode {
    let gpus = probe_amd_gpus();
    if json_mode {
        println!("[");
        for (i, g) in gpus.iter().enumerate() {
            let comma = if i + 1 < gpus.len() { "," } else { "" };
            println!(
                "  {{\"card\":\"{}\",\"pci\":\"{:04x}:{:04x}\",\"rev\":\"0x{:02x}\",\"subsys\":\"{:04x}:{:04x}\",\"vram_bytes\":{},\"vis_vram_bytes\":{},\"gtt_bytes\":{},\"vbios\":\"{}\",\"driver\":\"{}\",\"polaris10_match\":{}}}{comma}",
                g.card,
                g.vendor_id,
                g.device_id,
                g.revision_id,
                g.subsystem_vendor,
                g.subsystem_device,
                g.vram_total,
                g.vis_vram_total,
                g.gtt_total,
                g.vbios,
                g.driver,
                g.polaris10_match
            );
        }
        println!("]");
    } else if gpus.is_empty() {
        println!("No DRM GPUs detected under /sys/class/drm.");
    } else {
        for g in &gpus {
            println!(
                "{}: PCI {:04x}:{:04x} (rev 0x{:02x}, subsys {:04x}:{:04x}) driver={} polaris10={}",
                g.card,
                g.vendor_id,
                g.device_id,
                g.revision_id,
                g.subsystem_vendor,
                g.subsystem_device,
                g.driver,
                g.polaris10_match
            );
            println!(
                "  VRAM={} MiB, VisibleVRAM={} MiB, GTT={} MiB, VBIOS={}",
                g.vram_total / (1024 * 1024),
                g.vis_vram_total / (1024 * 1024),
                g.gtt_total / (1024 * 1024),
                g.vbios
            );
        }
    }
    ExitCode::SUCCESS
}

fn cmd_compare(args: &[String], json_mode: bool) -> ExitCode {
    let mut strict = false;
    let mut numerical = false;
    let mut test_name: Option<String> = None;
    let mut artifacts_dir = PathBuf::from("artifacts");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--strict" => strict = true,
            "--numerical" => numerical = true,
            "--json" => {}
            "--artifacts" => {
                if let Some(next) = args.get(i + 1) {
                    artifacts_dir = PathBuf::from(next);
                    i += 1;
                }
            }
            val if !val.starts_with("--") && test_name.is_none() => {
                test_name = Some(val.to_string());
            }
            _ => {}
        }
        i += 1;
    }

    let Some(test_name) = test_name else {
        eprintln!("error: `amdrive compare` requires <test-name>");
        return ExitCode::from(2);
    };
    if !strict && !numerical {
        strict = true;
    }

    let store = GoldenStore::new(&artifacts_dir);
    let reference = match store.load_reference_output(&test_name) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error loading reference for `{test_name}`: {e}");
            return ExitCode::from(1);
        }
    };
    let candidate = match store.load_candidate_output(&test_name) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error loading candidate for `{test_name}`: {e}");
            return ExitCode::from(1);
        }
    };

    if strict {
        let rep = compare_strict(&test_name, &reference, &candidate, 16);
        let _ = store.save_strict_diff(&rep);
        if json_mode {
            print!("{}", rep.to_json());
        } else {
            print!("{}", format_strict_report(&rep));
        }
        return if rep.passed {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }

    if !reference.len().is_multiple_of(4) || !candidate.len().is_multiple_of(4) {
        eprintln!("error: numerical f32 comparison requires 4-byte aligned buffers");
        return ExitCode::from(2);
    }
    let ref_f32: Vec<f32> = reference
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let cand_f32: Vec<f32> = candidate
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let rep = compare_f32_numerical(&test_name, &ref_f32, &cand_f32, NumericalConfig::default());
    if json_mode {
        print!("{}", rep.to_json());
    } else {
        println!(
            "Test: {} (NUMERICAL MODE)\nElements: {}\nBit-Exact: {}\nMax Abs Err: {:.6e}\nMax Rel Err: {:.6e}\nMax ULP Diff: {}\nNaN Mismatches: {}\nInf Mismatches: {}\nSigned-Zero Mismatches: {}\nStatus: {}",
            rep.test_name,
            rep.element_count,
            rep.bit_exact,
            rep.max_abs_error,
            rep.max_rel_error,
            rep.max_ulp_diff,
            rep.nan_mismatches,
            rep.inf_mismatches,
            rep.signed_zero_mismatches,
            if rep.numerical_passed {
                "NUMERICAL_PASS"
            } else {
                "FAIL"
            }
        );
    }
    if rep.numerical_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn cmd_test(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "--hardware") {
        if env::var("AMDRIVE_ISOLATED_HW_APPROVED").as_deref() != Ok("1") {
            eprintln!(
                "BLOCKED: hardware kernel tests are disabled by default for host safety.\n\
                 Do not replace the primary display GPU driver (`amdgpu`).\n\
                 Set AMDRIVE_ISOLATED_HW_APPROVED=1 only in an approved isolated test machine/VM."
            );
            return ExitCode::from(3);
        }
        eprintln!("BLOCKED: amdrive.ko native kernel bring-up is not yet implemented (Phase 4/5).");
        return ExitCode::from(3);
    }

    if args.iter().any(|a| a == "--offline") || args.is_empty() {
        let steps: &[(&str, &[&str])] = &[
            ("cargo", &["fmt", "--all", "--check"]),
            (
                "cargo",
                &[
                    "clippy",
                    "--workspace",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
            ),
            ("cargo", &["test", "--workspace"]),
        ];
        for (bin, step_args) in steps {
            println!("==> Running: {bin} {}", step_args.join(" "));
            let status = Command::new(bin).args(*step_args).status();
            match status {
                Ok(s) if s.success() => {}
                Ok(s) => {
                    eprintln!("FAILED: {bin} exited with {s}");
                    return ExitCode::from(1);
                }
                Err(e) => {
                    eprintln!("FAILED to spawn {bin}: {e}");
                    return ExitCode::from(1);
                }
            }
        }
        println!("OFFLINE GATE: PASS");
        return ExitCode::SUCCESS;
    }

    eprintln!("error: unsupported test flag(s): {}", args.join(" "));
    ExitCode::from(2)
}

fn cmd_status() -> ExitCode {
    match fs::read_to_string("STATUS.md").or_else(|_| fs::read_to_string("docs/STATUS.md")) {
        Ok(content) => {
            print!("{content}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error reading STATUS.md: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_report() -> ExitCode {
    println!("=== Reports (reports/) ===");
    if let Ok(entries) = fs::read_dir("reports") {
        let mut items: Vec<String> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        items.sort();
        for item in items {
            println!("  reports/{item}");
        }
    }
    println!("=== Golden References (artifacts/reference/) ===");
    if let Ok(entries) = fs::read_dir("artifacts/reference") {
        let mut items: Vec<String> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        items.sort();
        for item in items {
            println!("  artifacts/reference/{item}");
        }
    } else {
        println!("  (none captured yet)");
    }
    ExitCode::SUCCESS
}
