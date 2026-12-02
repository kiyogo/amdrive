# AMDRIVE PTX Instruction Support Matrix

**Compiler Crate:** `crates/amdrive-ptx` (`#![forbid(unsafe_code)]`)  
**Targets:**
1. **Native LLVM 21 AMDGPU IR (`llvm_ir.rs`)** -> `amdgcn-amd-amdhsa` (`gfx803` Polaris 10 ELF64)
2. **SAFE Milestone A SPIR-V 1.5 (`spirv.rs`)** -> Khronos Vulkan 1.2 `PhysicalStorageBuffer64` + `GLSL.std.450` (Mesa RADV on RX 590 GME)

**Honesty Rule:** Every unsupported opcode or warp-32 assumption fails fast at `cuModuleLoadData` with `CUDA_ERROR_INVALID_PTX` (backed by `PtxError::UnsupportedInstruction` / `PtxError::UnsupportedWarpOperation`) — zero silent skipping or CPU fallback.

---

## 1. Directives, Declarations & Literals

| Feature | Parser | LLVM 21 `gfx803` | SPIR-V 1.5 RADV | Hardware Verified (RX 590 GME) |
|---|---|---|---|---|
| `.version`, `.target`, `.address_size 64` | `SUPPORTED` | `SUPPORTED` | `SUPPORTED` | `VULKAN_HARDWARE_PASS` |
| `.visible .entry` / `.entry` | `SUPPORTED` | `SUPPORTED` | `SUPPORTED` | `VULKAN_HARDWARE_PASS` |
| `.func` + `call` (`.reg` & `.param` args/returns, non-recursive) | `SUPPORTED` (AST inline) | `SUPPORTED` | `SUPPORTED` | `VULKAN_HARDWARE_PASS` |
| `.reg .pred/.u8/.s8/.b8/.u16/.s16/.b16/.f16/.u32/.s32/.b32/.u64/.s64/.b64/.f32/.f64` | `SUPPORTED` | `SUPPORTED` | `SUPPORTED` | `VULKAN_HARDWARE_PASS` |
| `.shared [.align N] .T name[K]` | `SUPPORTED` | `addrspace(3)` LDS | `Workgroup` array | `VULKAN_HARDWARE_PASS` |
| `.local [.align N] .T name[K]` | `SUPPORTED` | `addrspace(5)` `alloca` | `Function` array | `VULKAN_HARDWARE_PASS` |
| IEEE hex floats (`0fXXXXXXXX`, `0dXXXXXXXXXXXXXXXX`), sci floats, `U` ints | `SUPPORTED` | `SUPPORTED` (exact hex) | `SUPPORTED` | `VULKAN_HARDWARE_PASS` |
| Benign `nvcc` metadata (`.file`, `.loc`, `.pragma`, `.maxntid`, `.reqntid`, nested `{}`) | `SUPPORTED` | N/A | N/A | `OFFLINE_PASS` |

---

## 2. Memory & Synchronization Instructions

| PTX Opcode | Types / Variants | LLVM 21 `gfx803` | SPIR-V 1.5 RADV | Status |
|---|---|---|---|---|
| `ld.param` | `.u32/.s32/.b32/.u64/.s64/.b64/.f32/.f64` | Kernel arg | `PushConstant` block | `VULKAN_HARDWARE_PASS` |
| `ld.global` / `st.global` | Scalar `.u8/.s8/.b8/.u16/.s16/.b16/.f16/.u32/.s32/.b32/.u64/.s64/.b64/.f32/.f64` | `addrspace(1)` | `PhysicalStorageBuffer` (`8/16/32/64`-bit native) | `VULKAN_HARDWARE_PASS` |
| `ld.global.v2` / `.v4`, `st.global.v2` / `.v4` | `{ %r1, %r2 }` / `{ %f1..%f4 }` | Consecutive `addrspace(1)` | Consecutive `PhysicalStorageBuffer` | `VULKAN_HARDWARE_PASS` |
| `ld.shared` / `st.shared` (scalar & `.v2`/`.v4`) | `.u32/.s32/.b32/.f32` | `addrspace(3)` `ds_read/write` | `Workgroup` `u32[]` | `VULKAN_HARDWARE_PASS` |
| `ld.local` / `st.local` (scalar & `.v2`/`.v4`) | `.u32/.s32/.b32/.f32` | `addrspace(5)` direct GEP | `Function` `u32[]` | `VULKAN_HARDWARE_PASS` |
| `cvta.to.global` / `cvta.to.shared` / `cvta.to.local` | `.u64` / `.u32` | Pass-through / ptr | Pass-through | `VULKAN_HARDWARE_PASS` |
| `atom.{global,shared}.{add,min,max,exch}` | `.u32/.s32/.b32` | `atomicrmw` | `OpAtomic{IAdd,SMin,UMin,SMax,UMax,Exchange}` | `VULKAN_HARDWARE_PASS` |
| `bar.sync 0` | Workgroup barrier | `@llvm.amdgcn.s.barrier` | `OpControlBarrier(Workgroup)` | `VULKAN_HARDWARE_PASS` |
| `membar.cta` / `membar.gl` / `membar.sys` | Memory ordering | `fence syncscope("workgroup"/"agent") seq_cst` | `OpMemoryBarrier` | `VULKAN_HARDWARE_PASS` |
| `ld.const`, `tex.*`, `surf.*`, `cp.async`, `atom.add.f32`, `atom.cas` | — | `REJECTED` (`UnsupportedInstruction`) | `REJECTED` | `NOT_IMPLEMENTED` |

---

## 3. Arithmetic, Logic, Conversion & Math Instructions

| PTX Opcode | Types / Modifiers | LLVM 21 `gfx803` | SPIR-V 1.5 RADV | Status |
|---|---|---|---|---|
| `mov` | All scalar types & special regs (`%tid`, `%ntid`, `%ctaid`, `%nctaid`) | `load/store/bitcast` | `OpLoad/OpStore/OpBitcast` | `VULKAN_HARDWARE_PASS` |
| `add`, `sub` | `32/64`-bit int/float, `.f16` (promoted via `v_cvt_f32_f16`/`v_cvt_f16_f32`) | `add/sub/fadd/fsub` | `OpIAdd/OpISub/OpFAdd/OpFSub` | `VULKAN_HARDWARE_PASS` |
| `mul` | `.lo`/`.rn` `32/64`-bit int/float, `.f16`, `mul.wide.{u32,s32}` | `mul/fmul/zext+mul` | `OpIMul/OpFMul/OpUConvert+OpIMul` | `VULKAN_HARDWARE_PASS` |
| `mad` | `.lo`/`.rn` `32/64`-bit int/float, `mad.wide.{u32,s32}` | `mul+add/fmul+fadd` | `OpIMul+OpIAdd/OpFMul+OpFAdd` | `VULKAN_HARDWARE_PASS` |
| `fma` | `.rn` `.f16`, `.f32`, `.f64` | `@llvm.fma.{f32,f64}` | `GLSL.std.450 Fma` | `VULKAN_HARDWARE_PASS` |
| `div`, `rem` | `32/64`-bit int (signed/unsigned), `div` float | `sdiv/udiv/fdiv/srem/urem` | `OpSDiv/OpUDiv/OpFDiv/OpSRem/OpUMod` | `VULKAN_HARDWARE_PASS` |
| `neg`, `abs`, `min`, `max` | `32/64`-bit int/float | `fneg/sub/@llvm.fabs/select` | `OpFNegate/OpSNegate/GLSL.{FAbs,SAbs,Min,Max}` | `VULKAN_HARDWARE_PASS` |
| `and`, `or`, `xor`, `not`, `shl`, `shr` | `.b32/.u32/.s32/.b64/.u64/.s64` (incl. 32-bit shift count on 64-bit value!), `not.pred` | `and/or/xor/shl/lshr/ashr` | `OpBitwise*/OpNot/OpLogicalNot/OpShift*` | `VULKAN_HARDWARE_PASS` |
| `sqrt`, `rsqrt`, `rcp`, `ex2`, `lg2`, `sin`, `cos` | `.f32` | `@llvm.{sqrt,exp2,log2,sin,cos}.f32` / `fdiv 1.0` | `GLSL.std.450` / `OpFDiv 1.0` | `VULKAN_HARDWARE_PASS` |
| `cvt` | Int<->Int, Int<->Float, `f32`<->`f64`, **`f16`<->`f32`**, **`f16`<->`f64`** | `sext/zext/trunc/sitofp/uitofp/fptosi/fptoui/fpext/fptrunc` | `Op*Convert` + `UnpackHalf2x16`/`PackHalf2x16` | `VULKAN_HARDWARE_PASS` |
| `selp` | All scalar types | `select i1` | `OpSelect` | `VULKAN_HARDWARE_PASS` |
| `setp` | `.eq/.ne/.lt/.le/.gt/.ge` on int & float | `icmp` / `fcmp` | `OpI*/OpU*/OpS*/OpFOrd*` | `VULKAN_HARDWARE_PASS` |

---

## 4. Control Flow, Predication & Warp-32 Handling

| Feature | LLVM 21 `gfx803` | SPIR-V 1.5 RADV | Status |
|---|---|---|---|
| Unconditional `bra` / `bra.uni` & structured loops | Direct CFG | Structured `OpLoopMerge` + `OpBranch` | `VULKAN_HARDWARE_PASS` |
| Conditional `@%p bra` / `@!%p bra` | `br i1` | Structured `OpSelectionMerge` + `OpBranchConditional` | `VULKAN_HARDWARE_PASS` |
| **Predicated non-branch instructions** (`@%p <inst>`, `@!%p <inst>`) | Per-inst guarded BB | Per-inst structured `OpSelectionMerge` | `VULKAN_HARDWARE_PASS` |
| `ret` / `@%p ret` | `ret void` | `OpReturn` | `VULKAN_HARDWARE_PASS` |
| Irreducible unstructured CFG | Supported in LLVM | Explicitly rejected (`UnsupportedInstruction`) | `SAFE_REJECT` |
| Warp-32 ops (`shfl`, `vote`, `match`, `redux`, `activemask`, `bar.warp`, `%laneid`, `%warpid`, `%lanemask_*`) | Explicitly rejected (`UnsupportedWarpOperation`) | Explicitly rejected (`UnsupportedWarpOperation`) | `SAFE_REJECT` (see `warp32-vs-wave64.md`) |
