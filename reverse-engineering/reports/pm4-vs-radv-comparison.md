# Offline Comparison: `amdrive-polaris` PM4 Compute IB vs Mesa 26.0.8 RADV (Polaris 10 / `gfx803`)

Date: `2026-12-03`
Reference Sources:
- Host Mesa `26.0.8-1ubuntu0.3` (`libvulkan_radeon.so`, `RADV_DEBUG=shaders` on live `AMD Radeon RX 590 GME`)
- Upstream Mesa `mesa/mesa@111f037e`: `src/amd/vulkan/winsys/amdgpu/radv_amdgpu_bo.c`, `radv_amdgpu_cs.c`, `src/amd/vulkan/radv_cmd_buffer.c`, `src/amd/common/ac_cmdbuf.c`
- Upstream Linux `torvalds/linux@693c2e04`: `drivers/gpu/drm/amd/amdgpu/gfx_v8_0.c`, `vid.h`, `gfx_8_0_d.h`, `gfx_8_0_sh_mask.h`

## 1. Side-by-Side Register & Packet Comparison

| Item | Mesa RADV / Linux `gfx_v8_0` Verified Behavior | `amdrive-polaris` (`pm4.rs`) | Parity Status |
|---|---|---|---|
| `COMPUTE_PGM_LO/HI` (`0x2E0C/0x2E0D`) | `va >> 8` (256B aligned), `HI = va >> 40` | `code_va >> 8` lo/hi | **MATCH** |
| `COMPUTE_PGM_RSRC1/2` (`0x2E12/0x2E13`) | Encodes VGPR/SGPR granules, `USER_SGPR`, `TGID_X/Y/Z`, `TIDIG_COMP_CNT`, `LDS_SIZE` (`bits [23:15]`, 512B granules) | Loaded directly from LLVM 21 `.rodata` `amdhsa::kernel_descriptor_t` + `encode_rsrc2_with_lds` | **MATCH** |
| `COMPUTE_RESOURCE_LIMITS` (`0x2E15`) | `0` (or CU wave limits) | `0` | **MATCH** |
| `COMPUTE_STATIC_THREAD_MGMT_SE0..3` (`0x2E16/17/19/1A`) | `S_00B858_SH0_CU_EN(spi_cu_en) \| SH1_CU_EN(spi_cu_en)` for SE `< max_se` (`0xFFFF_FFFF` in `gfx_v8_0.c`) | `0xFFFF_FFFF` across all 4 SEs (`max_se = 4` on RX 590 GME) | **MATCH** |
| `COMPUTE_START_X/Y/Z` (`0x2E04..0x2E06`) | `0, 0, 0` | `0, 0, 0` | **MATCH** |
| `COMPUTE_NUM_THREAD_X/Y/Z` (`0x2E07..0x2E09`) | `(block_x, block_y, block_z)` | `(block_x, block_y, block_z)` | **MATCH** |
| `COMPUTE_USER_DATA_0..15` (`0x2E40..0x2E4F`) | Matches shader's `USER_SGPR` ABI | Packed in strict `kernel_code_properties` bit order (`0..=6`) | **MATCH** |
| `PACKET3_DISPATCH_DIRECT` (`0x15`) | `PKT3(0x15, 3) \| PKT3_SHADER_TYPE_S(1)`, `(grid_x, grid_y, grid_z, dispatch_initiator)` | `0xC003_1502`, `(grid_x, grid_y, grid_z, 0x0000_0005)` | **MATCH** |
| `PACKET3_EVENT_WRITE` (`0x46`) | `EVENT_TYPE(7) \| EVENT_INDEX(4)` (`CS_PARTIAL_FLUSH = 0x407`) | `0x0000_0407` | **MATCH** |
| `PACKET3_ACQUIRE_MEM` (`0x58`) | `TC_WB \| TCL1 \| TC \| SH_KCACHE \| SH_ICACHE` (`0x28C4_0000`), full 40-bit range, `poll=0x0A` | `0x28C4_0000`, `0xFFFF_FFFF`, `0xFF`, `0`, `0`, `0x0A` | **MATCH** |
| IB Padding | `PKT3_NOP_PAD = 0xFFFF_1000` to `ib_size_align = 32` bytes (8 DWORDs) | `0xFFFF_1000` padded to 8 DWORDs | **MATCH** |
| **BO `GEM_VA` Mapping Flags** | `AMDGPU_VM_PAGE_READABLE \| AMDGPU_VM_PAGE_EXECUTABLE \| AMDGPU_VM_PAGE_WRITEABLE` + optional `VM_UPDATE_WAIT` | Experimental `launch_bo` omitted `AMDGPU_VM_PAGE_EXECUTABLE` and `VM_UPDATE_WAIT` | **DIVERGENCE FOUND (`incident-pm4-001`)** |

## 2. Live Mesa 26.0.8 RADV `gfx803` Disassembly Reference (`vector_add_i32`)

Captured safely via `RADV_DEBUG=shaders` on host RX 590 GME (`1002:6fdf`):
- Wavefront size: `64` (`min_subgroup_size = max_subgroup_size = 64`).
- Workgroup size: `64 x 1 x 1`.
- Compiled instructions: `s_load_dwordx8`/`x4` (descriptor loads), `s_lshl_b32 s0, s0, 6`, `v_add_u32_e32 v0, vcc, s0, v0`, `v_lshlrev_b32_e32 v0, 2, v0`, `buffer_load_dword` (2x), `v_add_u32_e32`, `buffer_store_dword`, `s_endpgm`.
- Confirms `amdrive-llvm`'s `gfx803` output (`v_add_u32_e32`, `flat_load_dword`, `flat_store_dword`, `s_endpgm`) targets the exact same Polaris 10 GCN 4.0 ISA.

## 3. Safe Development Policy Going Forward

- **Offline Validator:** Every Polaris 10 PM4 IB produced by `amdrive-polaris` is validated offline by `pm4::validate_compute_ib` against the exact rules above.
- **No Raw PM4 on Primary Display GPU:** Raw PM4 submission via `DRM_IOCTL_AMDGPU_CS` will ONLY be tested later in an isolated secondary-GPU or VFIO VM testbed (Milestone B).
- **Safe Milestone A Execution:** Real RX 590 GME compute execution for `amdrive-cuda` uses the official Mesa RADV Vulkan Compute interface over Linux `amdgpu 3.64.0`, compiling CUDA PTX dynamically via `amdrive-ptx` -> SPIR-V 1.0 alongside `amdrive-ptx` -> LLVM 21 -> `gfx803` ELF64!
