# AMDRIVE PTX Instruction Support Matrix

**Compiler Crate:** `crates/amdrive-ptx` (`#![forbid(unsafe_code)]`)  
**Phase IV Corpus Verification:** See [`ptx-corpus-phase4.md`](ptx-corpus-phase4.md) (`150/150` `PARSE_PASS`, `146/146` / `7,839/7,839` kernel `LLVM_IR_PASS` & `SPIRV_PASS` with `0` `OpSwitch` fallbacks, `150/150` live `cuModuleLoadData`).  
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
| `.shared [.align N] .T name[K]` & `.extern .shared .T name[];` | `SUPPORTED` (static + dynamic) | `addrspace(3)` + `external [0 x i8]` | `Workgroup` array + `OpSpecConstant(SpecId=0)` | `UNIT_PASS` (`VULKAN_HARDWARE_PASS` for static) |
| `.global` / `.const` initialized LUTs & zero-init arrays | `SUPPORTED` (scalar/nested/hex/float) | `addrspace(1)` initialized constant/global | `ModuleGlobalLayout` packed `global_base_ptr` (`PSB64`) | `UNIT_PASS` |
| `.extern .func` (`vprintf`), `trap`, `.param` array/local decls | `SUPPORTED` | `vprintf -> -1`, `@llvm.trap()`, `addrspace(5)` | `vprintf -> -1`, `trap -> OpReturn`; non-vprintf rejected | `UNIT_PASS` |
| IEEE hex floats (`0fXXXXXXXX`, `0dXXXXXXXXXXXXXXXX`), sci floats, `U` ints | `SUPPORTED` | `SUPPORTED` (exact hex) | `SUPPORTED` | `VULKAN_HARDWARE_PASS` |
| Benign `nvcc` metadata & scoped `{}` blocks | `SUPPORTED` (alpha-renamed) | N/A | N/A | `UNIT_PASS` |
| NVIDIA Fatbinary (`0xBA55ED50`) LZ4 + ZSTD decompression | `SUPPORTED` (pure-Rust RFC 8878) | N/A | N/A | `UNIT_PASS` (LZ4+ZSTD vs `/usr/bin/zstd`) |

---

## 2. Memory & Synchronization Instructions

| PTX Opcode | Types / Variants | LLVM 21 `gfx803` | SPIR-V 1.5 RADV | Status |
|---|---|---|---|---|
| `ld.param` (>128B / array / register-indirect `[%rd+off]`) | All scalar/vector/struct params | Kernel arg + slot copy | `ArgAbi::PushConstant` (`<=128B`) / `ArgAbi::StorageBuffer` (`>128B`) | `UNIT_PASS` (`VULKAN_HARDWARE_PASS` `<=128B`) |
| `ld.global` / `st.global` / generic flat `ld` / `st` | Scalar & `.v2`/`.v4` (`.u8..f64`), `[sym+off]` | `addrspace(1)` / flat | `PhysicalStorageBuffer` (`8/16/32/64`-bit) + symbol base | `UNIT_PASS` (`VULKAN_HARDWARE_PASS` global) |
| `ld.const` | Scalar & `.v2`/`.v4` `[sym+off]` / `[%rd]` | `addrspace(1)` constant | Packed `global_base_ptr` (`PSB64`) | `UNIT_PASS` |
| `ld.shared` / `st.shared` (scalar & `.v2`/`.v4`) | `.u8/.s8/.b8/.u16/.s16/.b16/.f16/.u32/.s32/.b32/.f32/.u64/.s64/.b64/.f64` | `addrspace(3)` `ds_read/write` | `Workgroup` `u32[]` (atomic `And`/`Or` sub-word stores) | `UNIT_PASS` |
| `ld.local` / `st.local` (scalar & `.v2`/`.v4`) | `.u8..f64` + body `.param` | `addrspace(5)` direct GEP | `Function` `u32[]` | `UNIT_PASS` |
| `cvta.to.global` / `cvta.to.shared` / `cvta.to.local` | `.u64` / `.u32` (incl. symbols) | Pass-through / ptr | Resolved global/param/shared/local ptr | `UNIT_PASS` |
| `atom.{global,shared}.{add,min,max,exch,and,or,xor}` & generic | `.u32/.s32/.b32` | `atomicrmw` | `OpAtomic*` (`Device`/`Workgroup`) | `UNIT_PASS` |
| `bar.sync 0` / `bar.red.{and,or,popc}.{pred,u32}` | Workgroup barrier + reduction | `@llvm.amdgcn.s.barrier` + LDS | `OpControlBarrier` + atomic LDS scratch | `UNIT_PASS` |
| `bar.warp.sync` | Sub-warp (32-lane) barrier | `fence("wavefront")` + `@llvm.amdgcn.wave.barrier` | `OpControlBarrier(Subgroup)` | `VULKAN_HARDWARE_PASS` |
| `membar.cta` / `membar.gl` / `membar.sys` | Memory ordering | `fence syncscope("workgroup"/"agent") seq_cst` | `OpMemoryBarrier` | `VULKAN_HARDWARE_PASS` |
| `tex.*`, `surf.*`, `cp.async`, `atom.add.f32`, `atom.cas` | — | `REJECTED` (`UnsupportedInstruction`) | `REJECTED` | `NOT_IMPLEMENTED` |

---

## 3. Arithmetic, Logic, Conversion & Math Instructions

| PTX Opcode | Types / Modifiers | LLVM 21 `gfx803` | SPIR-V 1.5 RADV | Status |
|---|---|---|---|---|
| `mov` (incl. vector `{a,b}` pack/unpack & `%globaltimer`, `%envreg*`) | All scalar/vector `{lo,hi}` bitcast pack/unpack, special regs | `load/store/bitcast/extractelement/insertelement` | Bitcast & shift/mask pack/unpack + special builtins | `UNIT_PASS` |
| `add`, `sub` | `8/16/32/64`-bit int/float, `.f16`, **`.f16x2`** | `add/sub/fadd/fsub/<2 x half>` | `OpIAdd/OpISub/OpFAdd/OpFSub` + `UnpackHalf2x16`/`PackHalf2x16` | `UNIT_PASS` |
| `mul` | `.lo`/`.hi`/`.wide`/`.rn` `16/32/64`-bit, `.f16`, **`.f16x2`** | `mul/fmul/zext+mul/<2 x half>`, 128-bit `mul.hi.u64/s64` | `OpIMul/OpFMul`, 32-bit partial-product `mul.hi` 64-bit, `v2f32` | `UNIT_PASS` |
| `mad`, `fma` | `.lo`/`.hi`/`.wide`/`.rn`, `.f16`, **`.f16x2`**, `.f32`, `.f64` | `mul+add/@llvm.fma`/`<2 x half>` | `OpIMul+OpIAdd` / `GLSL Fma` | `UNIT_PASS` |
| `dp4a` | `.s32.s32`, `.u32.u32`, `.s32.u32`, `.u32.s32` (software emulated on `gfx803`) | 4× byte extract (`sext`/`zext`) + `mul` + `add` | 4× byte extract (`<<`/`>>a`/`>>u`/`&`) + `OpIMul` + `OpIAdd` | `VULKAN_HARDWARE_PASS` |
| `div`, `rem` | `8/16/32/64`-bit int (signed/unsigned), `div` float | `sdiv/udiv/fdiv/srem/urem` | `OpSDiv/OpUDiv/OpFDiv/OpSRem/OpUMod` | `UNIT_PASS` |
| `neg`, `abs`, `min`, `max` | `8/16/32/64`-bit int/float, `.f16` | `fneg/sub/@llvm.fabs/select` | `OpFNegate/OpSNegate/GLSL.{FAbs,SAbs,Min,Max}` | `UNIT_PASS` |
| `and`, `or`, `xor`, `not`, `shl`, `shr` | `.pred`/`.b8..b64`, 32-bit shift count on 64-bit value | `and/or/xor/shl/lshr/ashr` | `OpBitwise*/OpNot/OpLogical*/OpShift*` | `VULKAN_HARDWARE_PASS` |
| `popc`, `clz`, `brev`, `bfe`, `bfi`, `prmt` | `popc`/`clz`/`brev` `.b32`/`.b64`, `bfe` `.{u,s}{32,64}`, `bfi` `.b32`/`.b64`, `prmt.b32` | `@llvm.{ctpop,ctlz,bitreverse}` / bitfield & byte-perm lowering | `OpBitCount`/`GLSL FindUMsb`/`OpBitReverse`/bitfield & byte-perm | `VULKAN_HARDWARE_PASS` |
| `sqrt`, `rsqrt`, `rcp`, `ex2`, `lg2`, `sin`, `cos` | `.f16`, `.f32`, `rcp.f64` & `sqrt.f64` | `@llvm.*` / `fdiv 1.0` | `GLSL.std.450` / `OpFDiv 1.0` | `UNIT_PASS` |
| `cvt` | Int<->Int (sub-word sign/zero norm), Int<->Float, `.rzi/.rni/.rmi/.rpi`, `.sat`, **`f16`**<->all | `sext/zext/trunc/sitofp/uitofp/fptosi/fptoui/fpext/fptrunc`/`roundeven` | `Op*Convert` + `GLSL.{Trunc,RoundEven,Floor,Ceil}` + `Half2x16` | `UNIT_PASS` |
| `selp` | All scalar types | `select i1` | `OpSelect` | `VULKAN_HARDWARE_PASS` |
| `setp` | `.eq/.ne/.lt/.le/.gt/.ge/.equ/.neu/.ltu/.leu/.gtu/.geu/.num/.nan/.lo/.ls/.hi/.hs` + `.and/.or/.xor` + `p\|q` | `icmp` / `fcmp o*/u*/ord/uno` | `OpI*/OpU*/OpS*/OpFOrd*/OpFUnord*` + `OpLogical*` | `UNIT_PASS` |

---

## 4. Control Flow, Predication & Warp-32 Handling

| Feature | LLVM 21 `gfx803` | SPIR-V 1.5 RADV | Status |
|---|---|---|---|
| Unconditional `bra` / `bra.uni` & structured loops | Direct CFG | Structured `OpLoopMerge` + `OpBranch` | `VULKAN_HARDWARE_PASS` |
| Conditional `@%p bra` / `@!%p bra` | `br i1` | Structured `OpSelectionMerge` + `OpBranchConditional` | `VULKAN_HARDWARE_PASS` |
| **Predicated non-branch instructions** (`@%p <inst>`, `@!%p <inst>`) | Per-inst guarded BB | Per-inst structured `OpSelectionMerge` | `VULKAN_HARDWARE_PASS` |
| `ret` / `@%p ret` / `exit` / `trap` | `ret void` / `@llvm.trap()` | `OpReturn` | `UNIT_PASS` |
| Irreducible unstructured CFG (`cfg.rs` + structurizer) | Supported in LLVM | Structured `OpLoopMerge` + `OpSelectionMerge` + `OpSwitch` state machine | `UNIT_PASS` |
| `shfl.sync.{idx,up,down,bfly}.b32` (incl. `d\|p`, clamp/segmask `c`, `.f32`) | Virtual 32-lane half-wave (`mbcnt` + `ds_bpermute`) | `GroupNonUniformShuffle` (`(hw_lane & 32) \| lane32`) | `VULKAN_HARDWARE_PASS` (see `warp32-dp4a-spec.md`) |
| `vote.sync.{ballot,any,all,uni}` + `vote.*.sync` aliases, `activemask.b32` | `@llvm.amdgcn.ballot.i64` half-selected + masked | `OpGroupNonUniformBallot` half-selected + masked | `VULKAN_HARDWARE_PASS` |
| `%laneid`, `%lanemask_{eq,lt,le,gt,ge}` | `mbcnt.{lo,hi} & 31` + 32-bit shifts | `SubgroupLocalInvocationId & 31` + 32-bit shifts | `VULKAN_HARDWARE_PASS` |
| Unimplemented warp ops (`match`, `redux`, `%warpid`) | Explicitly rejected (`UnsupportedWarpOperation`) | Explicitly rejected (`UnsupportedWarpOperation`) | `SAFE_REJECT` |
