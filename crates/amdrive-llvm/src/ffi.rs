//! Isolated dynamic FFI bindings to the system `libLLVM.so.21.1` AMDGPU C API.
//!
//! Runs the LLVM 21 New Pass Manager (`default<O2>`) before emitting `gfx803`
//! GCN assembly / ELF64 code objects so PTX virtual register `alloca addrspace(5)`
//! slots are promoted into hardware SGPRs/VGPRs (zero scratch spills for register-fit
//! kernels). Every `unsafe` block documents exact pointer validity and ownership.

use crate::LlvmError;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};

pub(crate) const LLVM_ASSEMBLY_FILE: c_int = 0;
pub(crate) const LLVM_OBJECT_FILE: c_int = 1;

const LLVM_CODEGEN_LEVEL_DEFAULT: c_int = 2;
const LLVM_RELOC_PIC: c_int = 2;
const LLVM_CODE_MODEL_DEFAULT: c_int = 0;
const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type InitFn = unsafe extern "C" fn();
type ContextCreateFn = unsafe extern "C" fn() -> *mut c_void;
type ContextDisposeFn = unsafe extern "C" fn(*mut c_void);
type CreateMemBufCopyFn = unsafe extern "C" fn(*const c_char, usize, *const c_char) -> *mut c_void;
type DisposeMemBufFn = unsafe extern "C" fn(*mut c_void);
type GetBufStartFn = unsafe extern "C" fn(*mut c_void) -> *const u8;
type GetBufSizeFn = unsafe extern "C" fn(*mut c_void) -> usize;
type ParseIrFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut *mut c_void, *mut *mut c_char) -> c_int;
type DisposeModuleFn = unsafe extern "C" fn(*mut c_void);
type GetTargetFromTripleFn =
    unsafe extern "C" fn(*const c_char, *mut *mut c_void, *mut *mut c_char) -> c_int;
type CreateTargetMachineFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *const c_char,
    *const c_char,
    c_int,
    c_int,
    c_int,
) -> *mut c_void;
type DisposeTargetMachineFn = unsafe extern "C" fn(*mut c_void);
type EmitToMemBufFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    c_int,
    *mut *mut c_char,
    *mut *mut c_void,
) -> c_int;
type DisposeMessageFn = unsafe extern "C" fn(*mut c_char);
type CreatePassBuilderOptsFn = unsafe extern "C" fn() -> *mut c_void;
type DisposePassBuilderOptsFn = unsafe extern "C" fn(*mut c_void);
type RunPassesFn =
    unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void, *mut c_void) -> *mut c_void;
type GetErrorMessageFn = unsafe extern "C" fn(*mut c_void) -> *mut c_char;
type DisposeErrorMessageFn = unsafe extern "C" fn(*mut c_char);

struct LlvmApi {
    _handle: *mut c_void,
    context_create: ContextCreateFn,
    context_dispose: ContextDisposeFn,
    create_mem_buf_copy: CreateMemBufCopyFn,
    dispose_mem_buf: DisposeMemBufFn,
    get_buf_start: GetBufStartFn,
    get_buf_size: GetBufSizeFn,
    parse_ir: ParseIrFn,
    dispose_module: DisposeModuleFn,
    get_target_from_triple: GetTargetFromTripleFn,
    create_target_machine: CreateTargetMachineFn,
    dispose_target_machine: DisposeTargetMachineFn,
    emit_to_mem_buf: EmitToMemBufFn,
    dispose_message: DisposeMessageFn,
    create_pass_builder_opts: CreatePassBuilderOptsFn,
    dispose_pass_builder_opts: DisposePassBuilderOptsFn,
    run_passes: RunPassesFn,
    get_error_message: GetErrorMessageFn,
    dispose_error_message: DisposeErrorMessageFn,
}

// SAFETY: Access to `LlvmApi` is strictly serialized behind `LLVM_LOCK` (Mutex).
unsafe impl Send for LlvmApi {}
unsafe impl Sync for LlvmApi {}

static LLVM_API: OnceLock<Result<LlvmApi, String>> = OnceLock::new();
static LLVM_LOCK: Mutex<()> = Mutex::new(());

fn load_symbol<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|e| e.to_string())?;
    // SAFETY: `handle` is a valid non-null dlopen handle and `cname` is NUL-terminated.
    let ptr = unsafe { dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("missing symbol `{name}`"));
    }
    // SAFETY: `T` is a C function pointer matching the verified `libLLVM.so.21.1` export signature.
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

fn init_llvm() -> Result<&'static LlvmApi, LlvmError> {
    let entry = LLVM_API.get_or_init(|| {
        let candidates = [
            "/usr/lib/x86_64-linux-gnu/libLLVM.so.21.1",
            "libLLVM.so.21.1",
            "libLLVM.so",
        ];
        let mut handle = ptr::null_mut();
        let mut last_err = String::from("no libLLVM candidate found");
        for path in candidates {
            if let Ok(cpath) = CString::new(path) {
                // SAFETY: `cpath` is a valid NUL-terminated C string.
                handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
                if !handle.is_null() {
                    break;
                }
                // SAFETY: `dlerror()` returns a valid NUL-terminated string or NULL.
                let err_ptr = unsafe { dlerror() };
                if !err_ptr.is_null() {
                    last_err = unsafe { CStr::from_ptr(err_ptr) }
                        .to_string_lossy()
                        .into_owned();
                }
            }
        }
        if handle.is_null() {
            return Err(last_err);
        }

        let init_target_info: InitFn = load_symbol(handle, "LLVMInitializeAMDGPUTargetInfo")?;
        let init_target: InitFn = load_symbol(handle, "LLVMInitializeAMDGPUTarget")?;
        let init_target_mc: InitFn = load_symbol(handle, "LLVMInitializeAMDGPUTargetMC")?;
        let init_asm_printer: InitFn = load_symbol(handle, "LLVMInitializeAMDGPUAsmPrinter")?;
        let init_asm_parser: InitFn = load_symbol(handle, "LLVMInitializeAMDGPUAsmParser")?;

        // SAFETY: One-time LLVM AMDGPU target registration inside `OnceLock`.
        unsafe {
            init_target_info();
            init_target();
            init_target_mc();
            init_asm_printer();
            init_asm_parser();
        }

        Ok(LlvmApi {
            _handle: handle,
            context_create: load_symbol(handle, "LLVMContextCreate")?,
            context_dispose: load_symbol(handle, "LLVMContextDispose")?,
            create_mem_buf_copy: load_symbol(handle, "LLVMCreateMemoryBufferWithMemoryRangeCopy")?,
            dispose_mem_buf: load_symbol(handle, "LLVMDisposeMemoryBuffer")?,
            get_buf_start: load_symbol(handle, "LLVMGetBufferStart")?,
            get_buf_size: load_symbol(handle, "LLVMGetBufferSize")?,
            parse_ir: load_symbol(handle, "LLVMParseIRInContext")?,
            dispose_module: load_symbol(handle, "LLVMDisposeModule")?,
            get_target_from_triple: load_symbol(handle, "LLVMGetTargetFromTriple")?,
            create_target_machine: load_symbol(handle, "LLVMCreateTargetMachine")?,
            dispose_target_machine: load_symbol(handle, "LLVMDisposeTargetMachine")?,
            emit_to_mem_buf: load_symbol(handle, "LLVMTargetMachineEmitToMemoryBuffer")?,
            dispose_message: load_symbol(handle, "LLVMDisposeMessage")?,
            create_pass_builder_opts: load_symbol(handle, "LLVMCreatePassBuilderOptions")?,
            dispose_pass_builder_opts: load_symbol(handle, "LLVMDisposePassBuilderOptions")?,
            run_passes: load_symbol(handle, "LLVMRunPasses")?,
            get_error_message: load_symbol(handle, "LLVMGetErrorMessage")?,
            dispose_error_message: load_symbol(handle, "LLVMDisposeErrorMessage")?,
        })
    });

    entry
        .as_ref()
        .map_err(|e| LlvmError::LibraryLoadFailed(e.clone()))
}

fn take_llvm_message(api: &LlvmApi, msg: *mut c_char) -> String {
    if msg.is_null() {
        return "unknown LLVM error".to_string();
    }
    // SAFETY: `msg` was allocated by LLVM and is NUL-terminated; disposed immediately after copy.
    let s = unsafe { CStr::from_ptr(msg) }
        .to_string_lossy()
        .into_owned();
    unsafe { (api.dispose_message)(msg) };
    s
}

pub(crate) fn emit_gfx803(ir: &str, codegen_type: c_int) -> Result<Vec<u8>, LlvmError> {
    let api = init_llvm()?;
    let _guard = LLVM_LOCK
        .lock()
        .map_err(|_| LlvmError::CodegenFailed("LLVM mutex poisoned".to_string()))?;

    let triple = CString::new("amdgcn-amd-amdhsa")
        .map_err(|e| LlvmError::TargetLookupFailed(e.to_string()))?;
    let cpu = CString::new("gfx803").map_err(|e| LlvmError::TargetLookupFailed(e.to_string()))?;
    let features = CString::new("").map_err(|e| LlvmError::TargetLookupFailed(e.to_string()))?;
    let passes =
        CString::new("default<O2>").map_err(|e| LlvmError::CodegenFailed(e.to_string()))?;
    let buf_name =
        CString::new("amdrive_module.ll").map_err(|e| LlvmError::IrParseFailed(e.to_string()))?;

    // SAFETY: Create isolated LLVMContext; disposed before returning.
    let ctx = unsafe { (api.context_create)() };
    if ctx.is_null() {
        return Err(LlvmError::CodegenFailed(
            "LLVMContextCreate returned NULL".to_string(),
        ));
    }

    let result = (|| -> Result<Vec<u8>, LlvmError> {
        // SAFETY: `ir.as_ptr()` is valid for `ir.len()` bytes; LLVM copies the range.
        // Ownership of `in_buf` is unconditionally transferred to `LLVMParseIRInContext`.
        let in_buf = unsafe {
            (api.create_mem_buf_copy)(ir.as_ptr().cast::<c_char>(), ir.len(), buf_name.as_ptr())
        };
        if in_buf.is_null() {
            return Err(LlvmError::IrParseFailed(
                "LLVMCreateMemoryBufferWithMemoryRangeCopy returned NULL".to_string(),
            ));
        }

        let mut module: *mut c_void = ptr::null_mut();
        let mut err_msg: *mut c_char = ptr::null_mut();
        // SAFETY: `ctx` and `in_buf` are valid; `LLVMParseIRInContext` consumes `in_buf`.
        let parse_rc = unsafe { (api.parse_ir)(ctx, in_buf, &mut module, &mut err_msg) };
        if parse_rc != 0 || module.is_null() {
            return Err(LlvmError::IrParseFailed(take_llvm_message(api, err_msg)));
        }

        let emit_res = (|| -> Result<Vec<u8>, LlvmError> {
            let mut target: *mut c_void = ptr::null_mut();
            let mut t_err: *mut c_char = ptr::null_mut();
            // SAFETY: `triple` is a valid NUL-terminated target triple string.
            let t_rc =
                unsafe { (api.get_target_from_triple)(triple.as_ptr(), &mut target, &mut t_err) };
            if t_rc != 0 || target.is_null() {
                return Err(LlvmError::TargetLookupFailed(take_llvm_message(api, t_err)));
            }

            // SAFETY: `target` and C strings are valid; `tm` is disposed before returning.
            let tm = unsafe {
                (api.create_target_machine)(
                    target,
                    triple.as_ptr(),
                    cpu.as_ptr(),
                    features.as_ptr(),
                    LLVM_CODEGEN_LEVEL_DEFAULT,
                    LLVM_RELOC_PIC,
                    LLVM_CODE_MODEL_DEFAULT,
                )
            };
            if tm.is_null() {
                return Err(LlvmError::CodegenFailed(
                    "LLVMCreateTargetMachine returned NULL".to_string(),
                ));
            }

            // Run LLVM 21 New Pass Manager (`default<O2>`) to promote alloca registers (SROA/mem2reg)
            // and optimize before AMDGPU gfx803 instruction selection.
            // SAFETY: `opts`, `module`, `passes`, `tm` are valid; `opts` is disposed immediately after.
            let pass_err = unsafe {
                let opts = (api.create_pass_builder_opts)();
                let err = (api.run_passes)(module, passes.as_ptr(), tm, opts);
                (api.dispose_pass_builder_opts)(opts);
                err
            };
            if !pass_err.is_null() {
                // SAFETY: `LLVMGetErrorMessage` consumes `pass_err` and returns an owned C string.
                let msg = unsafe {
                    let c = (api.get_error_message)(pass_err);
                    if c.is_null() {
                        "LLVMRunPasses failed".to_string()
                    } else {
                        let s = CStr::from_ptr(c).to_string_lossy().into_owned();
                        (api.dispose_error_message)(c);
                        s
                    }
                };
                unsafe { (api.dispose_target_machine)(tm) };
                return Err(LlvmError::CodegenFailed(msg));
            }

            let mut out_buf: *mut c_void = ptr::null_mut();
            let mut emit_err: *mut c_char = ptr::null_mut();
            // SAFETY: `tm` and `module` are valid; `out_buf` is disposed after copying bytes.
            let emit_rc = unsafe {
                (api.emit_to_mem_buf)(tm, module, codegen_type, &mut emit_err, &mut out_buf)
            };
            unsafe { (api.dispose_target_machine)(tm) };

            if emit_rc != 0 || out_buf.is_null() {
                return Err(LlvmError::CodegenFailed(take_llvm_message(api, emit_err)));
            }

            // SAFETY: `out_buf` is a non-null LLVMMemoryBufferRef; copy bytes before disposing.
            let bytes = unsafe {
                let start = (api.get_buf_start)(out_buf);
                let size = (api.get_buf_size)(out_buf);
                let data = if start.is_null() || size == 0 {
                    Vec::new()
                } else {
                    std::slice::from_raw_parts(start, size).to_vec()
                };
                (api.dispose_mem_buf)(out_buf);
                data
            };
            Ok(bytes)
        })();

        // SAFETY: `module` is valid and non-null, disposed exactly once.
        unsafe { (api.dispose_module)(module) };
        emit_res
    })();

    // SAFETY: `ctx` is valid and disposed after `module` is disposed.
    unsafe { (api.context_dispose)(ctx) };
    result
}
