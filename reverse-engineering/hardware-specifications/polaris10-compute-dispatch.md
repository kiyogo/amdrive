# Hardware Specification: Polaris 10 (`gfx803`) Compute Dispatch & AMDHSA Code Object Loading

Status: **EVIDENCE-BACKED SPECIFICATION**
Sources:
- `torvalds/linux@693c2e04`: `drivers/gpu/drm/amd/include/asic_reg/gca/gfx_8_0_d.h`, `gfx_8_0_sh_mask.h`, `drivers/gpu/drm/amd/amdgpu/gfx_v8_0.c`, `vid.h`
- `llvm/llvm-project@2158560a`: `llvm/include/llvm/Support/AMDHSAKernelDescriptor.h`, `AMDGPUUsage.html`
- Host Linux `7.0.0-44-generic` `/usr/include/drm/amdgpu_drm.h` & live `AMDGPU_INFO_DEV_INFO` / `AMDGPU_INFO_HW_IP_INFO` on `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`).

---

## 1. AMDHSA Kernel Descriptor (`kernel_descriptor_t`, 64 bytes)

Located in `.rodata` at symbol `<kernel_name>.kd` (`STT_OBJECT`, size `64`).

| Offset | Size | Field | Observed `vector_add_i32` (`gfx803`) |
|---|---|---|---|
| `0x00` | 4 | `group_segment_fixed_size` | `0` (bytes of static LDS) |
| `0x04` | 4 | `private_segment_fixed_size` | `0` (bytes of per-lane scratch after `-O2`) |
| `0x08` | 4 | `kernarg_size` | `288` (includes COv5/v6 hidden args) |
| `0x10` | 8 | `kernel_code_entry_byte_offset` | Relocated via `R_AMDGPU_REL64` to `<kernel_name>` in `.text` |
| `0x30` | 4 | `compute_pgm_rsrc1` | `0x00af0081` (VGPRs, SGPRs, float/denorm/IEEE/clamp) |
| `0x34` | 4 | `compute_pgm_rsrc2` | `0x0000139c` (`USER_SGPR=14`, `TGID_X/Y/Z=1`, `TIDIG=2`) |
| `0x38` | 2 | `kernel_code_properties` | `0x003f` (bits `0..5` enabled -> 14 user SGPRs) |

`kernel_code_properties` bit positions (from `AMDHSAKernelDescriptor.h`):
- Bit 0: `ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER` (4 SGPRs)
- Bit 1: `ENABLE_SGPR_DISPATCH_PTR` (2 SGPRs -> GPU VA of 64-byte HSA dispatch packet)
- Bit 2: `ENABLE_SGPR_QUEUE_PTR` (2 SGPRs)
- Bit 3: `ENABLE_SGPR_KERNARG_SEGMENT_PTR` (2 SGPRs -> GPU VA of kernarg buffer)
- Bit 4: `ENABLE_SGPR_DISPATCH_ID` (2 SGPRs)
- Bit 5: `ENABLE_SGPR_FLAT_SCRATCH_INIT` (2 SGPRs)
- Bit 6: `ENABLE_SGPR_PRIVATE_SEGMENT_SIZE` (1 SGPR)

## 2. Polaris 10 (`gfx803`) Compute SH Registers (`gfx_8_0_d.h`)

Base offset for `PACKET3_SET_SH_REG`: `SET_SH_REG_START = 0x2C00`.

| Register | Offset | Purpose |
|---|---|---|
| `mmCOMPUTE_DISPATCH_INITIATOR` | `0x2E00` | Dispatch flags (`COMPUTE_SHADER_EN=1<<0`, `FORCE_START_AT_000=1<<2`) |
| `mmCOMPUTE_START_X..Z` | `0x2E04..0x2E06` | Workgroup start offset (`0, 0, 0`) |
| `mmCOMPUTE_NUM_THREAD_X..Z` | `0x2E07..0x2E09` | Workgroup size (`block_dim_x`, `block_dim_y`, `block_dim_z`) |
| `mmCOMPUTE_PGM_LO` / `HI` | `0x2E0C` / `0x2E0D` | Shader entry GPU VA shifted right by 8 (`va >> 8` lo, `va >> 40` hi) |
| `mmCOMPUTE_PGM_RSRC1` / `RSRC2` | `0x2E12` / `0x2E13` | From `kernel_descriptor_t` (`LDS_SIZE` in `RSRC2[23:15]` = 512B granules) |
| `mmCOMPUTE_RESOURCE_LIMITS` | `0x2E15` | `0` (default unthrottled CU wave allocation) |
| `mmCOMPUTE_STATIC_THREAD_MGMT_SE0..1` | `0x2E16..0x2E17` | `0xFFFF_FFFF` (enable all CUs on SE0/SE1) |
| `mmCOMPUTE_TMPRING_SIZE` | `0x2E18` | `0` when `private_segment_fixed_size == 0` |
| `mmCOMPUTE_STATIC_THREAD_MGMT_SE2..3` | `0x2E19..0x2E1A` | `0xFFFF_FFFF` (enable all CUs on SE2/SE3) |
| `mmCOMPUTE_USER_DATA_0..15` | `0x2E40..0x2E4F` | User SGPRs `s0..s15` packed per `kernel_code_properties` |

## 3. PM4 Compute Indirect Buffer Sequence (`gfx_v8_0.c`)

1. **Pre-dispatch cache invalidate**: `PACKET3_ACQUIRE_MEM` (`0x58`, 6 payload DWORDs):
   - `cp_coher_cntl = 0x28C4_0000` (`TC_WB | TCL1 | TC | SH_KCACHE | SH_ICACHE`)
   - `cp_coher_size = 0xFFFF_FFFF`, `cp_coher_size_hi = 0xFF`, `base = 0`, `base_hi = 0`, `poll = 0x0A`
2. **Program compute SH state**:
   - `COMPUTE_STATIC_THREAD_MGMT_SE0..1` (`0xFFFF_FFFF`), `SE2..3` (`0xFFFF_FFFF`)
   - `COMPUTE_RESOURCE_LIMITS` (`0`), `COMPUTE_TMPRING_SIZE` (`0`)
   - `COMPUTE_START_X/Y/Z` (`0, 0, 0`)
   - `COMPUTE_NUM_THREAD_X/Y/Z` (`block_x, block_y, block_z`)
   - `COMPUTE_PGM_LO/HI` (`(code_va >> 8) as u32`, `(code_va >> 40) as u32`)
   - `COMPUTE_PGM_RSRC1/RSRC2` (from kernel descriptor, with updated `LDS_SIZE` if dynamic LDS > 0)
   - `COMPUTE_USER_DATA_0..N` (dispatch packet VA, kernarg VA, etc.)
3. **Dispatch**: `PACKET3_DISPATCH_DIRECT` (`0x15`, `grid_x`, `grid_y`, `grid_z`, `0x0000_0005`).
4. **Wait for compute wavefronts**: `PACKET3_EVENT_WRITE` (`0x46`, `0x0000_0407` = `CS_PARTIAL_FLUSH`).
5. **Post-dispatch cache flush**: `PACKET3_ACQUIRE_MEM` (`0x58`, `cp_coher_cntl = 0x28C4_0000`).
6. **IB Alignment**: Pad to 32-byte (`8`-DWORD) boundary (`ib_size_align = 32` verified live) with `0xFFFF_1000` (`PACKET3(PACKET3_NOP, 0x3FFF)`).

## 4. Linux 7.0 AMDGPU DRM UAPI Verification (Milestone A Development Backend)

Verified via C header compilation against `/usr/include/drm/amdgpu_drm.h` on live host:
- `DRM_IOCTL_AMDGPU_CTX = 0xC0106442` (`sizeof(drm_amdgpu_ctx_in) = 16`)
- `DRM_IOCTL_AMDGPU_BO_LIST = 0xC0186443` (`sizeof(drm_amdgpu_bo_list_in) = 24`)
- `DRM_IOCTL_AMDGPU_CS = 0xC0186444` (`sizeof(drm_amdgpu_cs_in) = 24`)
- `DRM_IOCTL_AMDGPU_INFO = 0x40206445` (`AMDGPU_INFO_TIMESTAMP = 0x05`)
- `DRM_IOCTL_AMDGPU_GEM_VA = 0x40406448` (`sizeof(drm_amdgpu_gem_va) = 64`)
- `DRM_IOCTL_AMDGPU_WAIT_CS = 0xC0206449` (`sizeof(drm_amdgpu_wait_cs_in) = 32`)
- Valid live RX 590 GME GPU VA range: `[0x10000, 0x1fffbf0000]` (4 KiB aligned).
- Available hardware compute rings (`AMDGPU_HW_IP_COMPUTE`): `ver 8.0`, `avail_rings = 0xf` (4 rings).
