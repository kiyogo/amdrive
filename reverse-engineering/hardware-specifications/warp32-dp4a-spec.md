# Phase III Hardware & Compiler Specification: Warp-32 on AMD Wave64 (`gfx803`) & Software-Emulated DP4A

**Target Hardware:** AMD Radeon RX 590 GME (`1002:6fdf`, Polaris 10 / GCN 4.0 `gfx803`, 36 CUs, Wave64)  
**Dual Compilation Backends:**
1. **Track A (Live RX 590 GME Execution):** `amdrive-ptx` SPIR-V 1.5 (`PhysicalStorageBuffer64` + `GroupNonUniform` / `GroupNonUniformBallot` / `GroupNonUniformShuffle`) over Mesa RADV Vulkan 1.2+
2. **Track B (Native `gfx803` ELF64):** `amdrive-ptx` LLVM 21 IR -> `libLLVM.so.21.1` (`amdgcn-amd-amdhsa`, `-mcpu=gfx803`, `-O2`, zero-scratch verified)

**Authoritative Upstream References (pinned in `reference/manifest.toml`):**
- NVIDIA PTX ISA 7.x/8.x Specification (`shfl.sync`, `vote.sync`, `activemask`, `bar.warp.sync`, `%laneid`, `%lanemask_*`, `dp4a`)
- Khronos SPIR-V 1.5 & Vulkan 1.1/1.2 Subgroup Specification (`OpGroupNonUniformBallot`, `OpGroupNonUniformShuffle`, `BuiltIn SubgroupLocalInvocationId`, `Scope Subgroup`)
- `mesa/mesa@111f037ed505dd4a3676ea050036468902b27e2f` (RADV/ACO Polaris 10 `gfx803` Wave64 subgroup lowering -> `s_mov_b64 exec`, `v_cmp`, `ds_bpermute_b32`)
- `llvm/llvm-project@2158560ac7fe8ad97dd59ac845a3cc74da0be4d5` (AMDGPU `llvm.amdgcn.mbcnt.{lo,hi}`, `llvm.amdgcn.ballot.i64`, `llvm.amdgcn.ds.bpermute`, `llvm.amdgcn.wave.barrier`)
- `vosen/ZLUDA@eb89ae3b23b2abaf8480e496fdd5d51f0651d330` (Warp-32 emulation over Wave64 architectural reference)
- AMD GCN3/GCN4 ISA Reference Manual (`v_mbcnt_lo_u32_b32`, `v_mbcnt_hi_u32_b32`, `ds_bpermute_b32`, `v_bfe_i32`, `v_bfe_u32`, `v_mad_i32_i24`, `v_mad_u32_u24`)

---

## 1. Live RX 590 GME Vulkan Subgroup Evidence

Directly probed via `vkGetPhysicalDeviceProperties2` + `VkPhysicalDeviceSubgroupProperties` (`sType = 1000094000`) on the physical host RX 590 GME:

| Property | Measured Live Value | Meaning for AMDRIVE |
|---|---|---|
| Device | `AMD Radeon RX 590 GME (RADV POLARIS10)` (`1002:6fdf`) | Physical Polaris 10 `gfx803` |
| Vulkan API | `1.4.335` (runtime requests Vulkan 1.2) | Core Vulkan 1.1 Subgroup ops require zero extra extensions |
| `subgroupSize` | **`64`** | Hardware Wave64 (Polaris GCN 4.0 has no Wave32 mode) |
| `supportedStages` | `0x3f` (includes `VK_SHADER_STAGE_COMPUTE_BIT = 0x20`) | Compute shader subgroups fully supported |
| `supportedOperations` | `0x6ff` (`BASIC \| VOTE \| ARITHMETIC \| BALLOT \| SHUFFLE \| SHUFFLE_RELATIVE \| CLUSTERED \| QUAD`) | Full hardware ballot + arbitrary-index `ds_bpermute_b32` shuffle |

**Why Vulkan Subgroup (`OpGroupNonUniform*`) Beats Workgroup-LDS Emulation:**
- An LDS-backed emulation (`s_warp_val[blockDim]` + `OpControlBarrier(Workgroup)`) **deadlocks** whenever a PTX warp collective (`shfl.sync`, `vote.sync`, `bar.warp.sync`) executes inside divergent control flow where only a subset of warps or lanes enter the branch.
- `OpGroupNonUniformBallot` and `OpGroupNonUniformShuffle` execute directly on the hardware Wave64 `EXEC` mask and `ds_bpermute_b32` crossbar with **zero workgroup barriers, zero deadlock under divergence, and zero extra LDS consumption**.

---

## 2. Virtual Warp-32 Partitioning over Hardware Wave64

Each hardware Polaris 10 wavefront executes 64 lanes (`hw_lane` in `0..63`) in lockstep under a 64-bit `EXEC` mask. AMDRIVE partitions every Wave64 cleanly into two strictly isolated 32-lane virtual warps:

```text
hw_lane   = SubgroupLocalInvocationId          (SPIR-V BuiltIn 41)
          = mbcnt.hi(-1, mbcnt.lo(-1, 0))      (LLVM AMDGPU gfx803)

half_base = hw_lane & 32                       // 0 for lanes 0..31 (Warp 0), 32 for lanes 32..63 (Warp 1)
is_upper  = (hw_lane >= 32)                    // false for Warp 0, true for Warp 1
lane32    = hw_lane & 31                       // 0..31 (exact CUDA %laneid)
```

**Correctness Invariants:**
1. **Zero Cross-Warp Leakage:** Warp 0 (`hw_lane` `0..31`) ONLY reads low 32 bits (`ballot.x` / low 32 bits of `i64` ballot) and ONLY addresses Wave64 shuffle lanes `0 | src_lane32` in `0..31`. Warp 1 (`hw_lane` `32..63`) ONLY reads high 32 bits (`ballot.y` / high 32 bits of `i64` ballot) and ONLY addresses Wave64 shuffle lanes `32 | src_lane32` in `32..63`.
2. **Partial Workgroups (`blockDim` = 17, 33, 48, 65, 96, ...):** Hardware `EXEC` disables out-of-range lanes automatically. For `blockDim = 33`, Warp 0 sees `active32 = 0xFFFF_FFFF` and Warp 1 (lane 32 only) sees `active32 = 0x0000_0001`.
3. **Divergent Control Flow (`if (lane < 16)`, `if (tid & 1)`, predicated `@%p`):** Both `OpGroupNonUniformBallot` and `@llvm.amdgcn.ballot.i64` evaluate strictly over the currently active `EXEC` lanes, and `ds_bpermute_b32` executes without stalling inactive lanes.
4. **Wave32 Portability:** If the emitted SPIR-V ever runs on a Wave32 GPU (`subgroupSize = 32`), `is_upper` is always `false` and `half_base` is always `0`, so every formula degenerates cleanly to native 32-lane operations.

---

## 3. Exact Instruction Lowering Rules

### 3.1 Special Registers (`%laneid`, `%lanemask_*`)

All 32-bit shifts use `lane32` strictly in `0..31` (zero shift-by-32 UB):

| PTX Special Reg | Exact 32-Bit Formula | Edge Case `lane32 = 0` | Edge Case `lane32 = 31` |
|---|---|---|---|
| `%laneid` | `lane32` | `0` | `31` |
| `%lanemask_eq` | `eq = 1u << lane32` | `0x0000_0001` | `0x8000_0000` |
| `%lanemask_lt` | `lt = (1u << lane32) - 1u` | `0x0000_0000` | `0x7FFF_FFFF` |
| `%lanemask_le` | `le = eq \| lt` | `0x0000_0001` | `0xFFFF_FFFF` |
| `%lanemask_gt` | `gt = ~le` | `0xFFFF_FFFE` | `0x0000_0000` |
| `%lanemask_ge` | `ge = ~lt` | `0xFFFF_FFFF` | `0x8000_0000` |

### 3.2 `activemask.b32 d;`

- Compute 64-bit ballot of constant `true`:
  - **SPIR-V 1.5:** `b = OpGroupNonUniformBallot(uvec4, Scope::Subgroup, OpConstantTrue)` -> `OpSelect(u32, is_upper, b.y, b.x)`
  - **LLVM 21:** `b = call i64 @llvm.amdgcn.ballot.i64(i1 true)` -> `select i1 %is_upper, i32 trunc(lshr b, 32), i32 trunc(b)`

### 3.3 `vote.sync` (`ballot`, `any`, `all`, `uni`)

Supports both canonical (`vote.sync.{ballot,any,all,uni}.{b32,pred}`) and alias (`vote.{ballot,any,all,uni}.sync[.{b32,pred}]`) modifier orders, optional predicate negation (`!%p`), and integer literal predicates (`0`/`1`):

```ptx
vote.sync.ballot.b32 d, {!}a, membermask;
vote.sync.any.pred   d, {!}a, membermask;
vote.sync.all.pred   d, {!}a, membermask;
vote.sync.uni.pred   d, {!}a, membermask;
```

Let `ballot_p` = 32-bit half-selected ballot of `{!}a`, `active32` = 32-bit half-selected ballot of `true`, `participating = active32 & membermask`, `masked = ballot_p & membermask`:

- **`.ballot`:** `d = masked` (`u32`)
- **`.any`:** `d = (masked != 0)` (`bool`)
- **`.all`:** `d = (masked == participating)` (`bool`)
- **`.uni`:** `d = (masked == 0) || (masked == participating)` (`bool`)

> **Why not `OpGroupNonUniformAll` / `OpGroupNonUniformAny`?** Those SPIR-V instructions reduce across all 64 Wave64 lanes and ignore `membermask`, causing cross-warp contamination between lanes `0..31` and `32..63`. Computing all four modes from the half-selected 32-bit ballot guarantees exact sub-warp isolation and `membermask` fidelity.

### 3.4 `shfl.sync.{idx,up,down,bfly}.b32 d[|p], a, b, c, membermask;`

Matches NVIDIA PTX ISA formal pseudocode bit-for-bit (including optional predicate destination `d|p` and `_` discard sink):

```text
bval     = b & 31
cval     = c & 31
segmask  = (c >> 8) & 31
inv_seg  = segmask ^ 31
min_lane = lane32 & segmask
max_lane = min_lane | (cval & inv_seg)

mode .up:
  j_signed = (i32)lane32 - (i32)bval         // range [-31..31]
  pval     = (j_signed >=s (i32)max_lane)    // SIGNED compare prevents u32 wrap bug!
mode .down:
  j        = lane32 + bval                   // range [0..62]
  pval     = (j <=u max_lane)
mode .bfly:
  j        = lane32 ^ bval                   // range [0..31]
  pval     = (j <=u max_lane)
mode .idx:
  j        = min_lane | (bval & inv_seg)     // range [0..31]
  pval     = (j <=u max_lane)

src_lane32 = pval ? j : lane32               // clamped out-of-bounds copies own lane `a`
src_hw     = half_base | src_lane32          // strictly within same 32-lane half-wave!
```

Hardware shuffle emission:
- **SPIR-V 1.5:** `res = OpGroupNonUniformShuffle(u32, Scope::Subgroup, a_u32, src_hw)` (RADV ACO compiles to `ds_bpermute_b32`).
- **LLVM 21:** `byte_addr = shl i32 %src_hw, 2`, `res = call i32 @llvm.amdgcn.ds.bpermute(i32 %byte_addr, i32 %a)` (emits `ds_bpermute_b32`).
- If `d != "_"`, store `res` to `d` (with automatic `u32 <-> f32` bitcast if `d`/`a` are `.f32`).
- If optional `|p` is present and `p != "_"`, store `pval` to `p`.

### 3.5 `bar.warp.sync membermask;`

Parsed as `opcode = "bar"`, `modifiers = [".warp", ".sync"]` (distinct from workgroup `bar.sync 0`):
- **SPIR-V 1.5:** `OpControlBarrier(Scope::Subgroup (3), Scope::Subgroup (3), AcquireRelease | UniformMemory | SubgroupMemory | WorkgroupMemory (0x1C8))` — subgroup-only barrier, never emits `s_barrier` workgroup stall.
- **LLVM 21:** `fence syncscope("wavefront") acq_rel` + `call void @llvm.amdgcn.wave.barrier()` — prevents compiler reordering across intra-wave communication without emitting workgroup `s_barrier`.

---

## 4. Software-Emulated DP4A on Polaris 10 (`gfx803`)

Polaris 10 (`gfx803`, GCN 4.0) does **not** possess `v_dot4_i32_i8` hardware instructions (introduced in `gfx906` / Vega 20). AMDRIVE lowers all four PTX ISA DP4A variants exactly in 32-bit two's-complement wrapping arithmetic:

```ptx
dp4a.s32.s32 d, a, b, c;   // signed i8 bytes in a, signed i8 bytes in b
dp4a.u32.u32 d, a, b, c;   // unsigned u8 bytes in a, unsigned u8 bytes in b
dp4a.s32.u32 d, a, b, c;   // signed i8 bytes in a, unsigned u8 bytes in b
dp4a.u32.s32 d, a, b, c;   // unsigned u8 bytes in a, signed i8 bytes in b
```

For each byte lane `k in {0, 1, 2, 3}` (little-endian: byte `k` = bits `[8k+7 : 8k]`):
- **Unsigned byte extraction (`u8 -> u32`, range `[0, 255]`):**
  - `k = 0`: `x & 0xFF`
  - `k = 1`: `(x >>u 8) & 0xFF`
  - `k = 2`: `(x >>u 16) & 0xFF`
  - `k = 3`: `x >>u 24`
- **Signed byte extraction (`i8 -> i32`, range `[-128, +127]`):**
  - **SPIR-V 1.5:** `((x << (24 - 8*k)) >>a 24)` (for `k = 3`, simply `x >>a 24`) — RADV ACO folds to 1-cycle Polaris `v_bfe_i32`.
  - **LLVM 21:** `trunc (lshr i32 %x, 8*k) to i8` + `sext i8 to i32` (or `zext i8 to i32` for unsigned) — LLVM 21 `-O2` folds to Polaris `v_bfe_i32` / `v_bfe_u32` and fast 24-bit `v_mad_i32_i24` / `v_mad_u32_u24`.
- **Accumulation:**
  `d = (((((c + a0*b0) + a1*b1) + a2*b2) + a3*b3))` using wrapping 32-bit integer `mul` and `add` (no `nsw`/`nuw`).
  Because `|ak * bk| <= 255 * 255 = 65025`, intermediate products never overflow 32 bits, and final addition with `c` wraps modulo `2^32` identically to NVIDIA SM 6.1+ `IDP4A`.

---

## 5. Honesty & Remaining Unsupported Operations

- `CU_DEVICE_ATTRIBUTE_WARP_SIZE` / `cudaDeviceProp::warpSize` continues to report **`64`** honestly for Polaris 10 (`gfx803`).
- Unimplemented warp-32 collectives (`match.any.sync`, `match.all.sync`, `redux.sync`, `%warpid`) continue to fail fast at `cuModuleLoadData` with `PtxError::UnsupportedWarpOperation` (`CUresult::CUDA_ERROR_INVALID_PTX`) — zero silent skipping or CPU fallback.
