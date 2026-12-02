# NVIDIA Warp-32 vs AMD Polaris Wavefront-64 Technical Specification

**Target Hardware:** AMD Radeon RX 590 GME (`1002:6fdf`, Polaris 10 / GCN 4.0 `gfx803`)  
**Reference Sources:**
- AMD GCN3/GCN4 ISA Reference Manual (`EXEC` 64-bit mask, `v_mbcnt_lo_u32_b32` / `v_mbcnt_hi_u32_b32`, `ds_swizzle_b32`, `ds_bpermute_b32`)
- LLVM AMDGPUUsage (`llvm/llvm-project@2158560a`)
- `vosen/ZLUDA@eb89ae3b` (`ptx/src/pass/`)
- NVIDIA PTX ISA 7.x Specification (`%laneid`, `%lanemask_*`, `shfl.sync`, `vote.sync`, `activemask`, `bar.warp.sync`)

---

## 1. Fundamental Execution-Width Mismatch

| Architectural Property | NVIDIA CUDA (SM 6.1 / 7.x / 8.x) | AMD Polaris 10 (`gfx803`, GCN 4.0) |
|---|---|---|
| SIMT execution unit | Warp = **32 lanes** | Wavefront = **64 lanes** |
| Active lane mask width | 32-bit (`u32`, e.g., `0xffffffff`) | 64-bit (`EXEC_LO` + `EXEC_HI`, `u64`) |
| `CU_DEVICE_ATTRIBUTE_WARP_SIZE` | `32` | **`64`** (honestly reported by `amdrive`) |
| Lane ID range (`%laneid`) | `0 .. 31` | `0 .. 63` (via `v_mbcnt_lo/hi`) |
| Max waves / CU (SM) | 64 warps / SM (2048 threads) | 40 wave64 / CU (4 SIMDs × 10 waves) |
| Synchronize sub-block unit | `bar.warp.sync membermask` (32-bit mask) | Implicit lockstep across 64 lanes (`s_nop` / `s_barrier` for cross-wave) |

---

## 2. Silent Correctness Hazards (Why Naive Mapping Breaks Real Code)

1. **Hardcoded `32` / `>> 5` / `& 31` in CUDA C++ compiled to PTX:**
   - Many CUDA reduction kernels (including `llama.cpp` warp reductions and PyTorch softmax kernels) assume `warpSize == 32` at compile time (`constexpr int WARP_SIZE = 32`), shifting a 32-bit `membermask` (`0xffffffff`) into `shfl.sync.down.b32` or `vote.sync.ballot.b32`.
   - Running a 32-bit ballot directly on a 64-lane wavefront silently truncates lanes `32..63`, corrupting reductions and causing deadlocks if upper-half lanes depend on ballot counts.
2. **Sub-wave Shuffle Cross-Boundary Leakage:**
   - `shfl.sync.down.b32 %d, %a, delta, c=31, 0xffffffff` clamps at lane 31 on NVIDIA.
   - A naive `ds_bpermute_b32` using hardware `lane_id + delta` across a 64-lane wavefront leaks data from lane 32 into lane 31 unless explicitly segmented into two virtual 32-lane half-waves (`half_base = lane_id & 32`, `clamped = half_base | min((lane_id & 31) + delta, 31)`).
3. **`%lanemask_lt` / `%lanemask_eq`:**
   - On NVIDIA, `%lanemask_lt` is a 32-bit bitmask `(1u << lane) - 1`. On `gfx803`, `lane >= 32` overflows a 32-bit shift (`UB` in both LLVM IR and SPIR-V).
4. **Independent Thread Scheduling (Volta+ `sm_70+`):**
   - PTX 6.0+ `sync` variants (`shfl.sync`, `vote.sync`, `match.sync`, `bar.warp.sync`) rely on Volta's per-thread program counters and convergence barriers; GCN 4.0 executes all 64 lanes under a single scalar PC + 64-bit `EXEC` mask.

---

## 3. `amdrive` Policy & Engineering Roadmap

1. **Honest Reporting (Active Now):**
   - `cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_WARP_SIZE)` and `cudaGetDeviceProperties().warpSize` ALWAYS return **`64`** on RX 590 GME — never spoofing `32`.
2. **Explicit Fail-Fast Rejection (Active Now, Zero Silent Corruption):**
   - Both `crates/amdrive-ptx/src/llvm_ir.rs` and `crates/amdrive-ptx/src/spirv.rs` explicitly reject warp-32 opcodes (`shfl`, `vote`, `match`, `redux`, `activemask`, `bar.warp`) and warp-32 special registers (`%laneid`, `%warpid`, `%lanemask_eq`, `%lanemask_lt`) with `PtxError::UnsupportedWarpOperation`, surfaced via `CUresult::CUDA_ERROR_INVALID_PTX`.
   - Block-wide reductions MUST use `.shared` LDS + `bar.sync 0`, which is 100% portable and verified bit-exact on RX 590 GME (`reduce_sum_i32`, `rmsnorm_f32`, `cublasSdot_v2`).
3. **Future Safe Wave-32-over-Wave-64 Emulation Design (Track A Phase III):**
   - Emulate two independent 32-lane virtual warps inside each hardware 64-lane Polaris wavefront (`v_lane = hw_lane & 31`, `v_half = hw_lane >> 5`):
     - `activemask`: `(exec >> (v_half * 32)) & 0xFFFFFFFF`
     - `vote.ballot.sync(pred, mask)`: `(s_ballot_b64(pred) >> (v_half * 32)) & mask`
     - `shfl.sync.{idx,up,down,bfly}`: compute target `v_lane` clamped inside `[0..31]`, add `v_half * 32`, execute `ds_bpermute_b32` (LLVM `gfx803`) or `SubgroupShuffle` / LDS fallback (SPIR-V Vulkan 1.2).
   - Must pass strict differential validation across ALL 64 lanes with divergent predicates before ever enabling by default.
