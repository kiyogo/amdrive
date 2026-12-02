# Hardware Specification: Polaris 10 (`gfx803`) MMIO, SDMA v3.0/v3.1, & GMC v8 40-bit GPUVM

Status: **EVIDENCE-BACKED SPECIFICATION**
Primary Reference: `torvalds/linux` commit `693c2e04e3f1d4c59af236e1211b7b8cb165a790` (2026-12-01) under `drivers/gpu/drm/amd/`.

---

## 1. Polaris 10 / Volcanic Islands MMIO Register Map (`DWORD` Indices)

AMDGPU `mm*` constants are 32-bit `DWORD` offsets inside the PCIe MMIO BAR (BAR5 on Polaris 10). The PCIe byte offset is `dword_offset * 4` (`RegOffset::byte_offset()` in [`crates/amdrive-polaris/src/mmio.rs`](../../crates/amdrive-polaris/src/mmio.rs)).

### 1.1 BIF v5.0 (`include/asic_reg/bif/bif_5_0_d.h`, `bif_5_0_sh_mask.h`)

| Register | DWORD Offset | Byte Offset | Bitfields / Notes |
|---|---:|---:|---|
| `mmMM_INDEX` | `0x0000` | `0x0000` | Indirect MMIO address index low |
| `mmMM_DATA` | `0x0001` | `0x0004` | Indirect MMIO data aperture |
| `mmMM_INDEX_HI` | `0x0006` | `0x0018` | Indirect MMIO address index high |
| `mmPCIE_INDEX_2` | `0x000C` | `0x0030` | PCIe indirect register index 2 |
| `mmPCIE_INDEX` | `0x000E` | `0x0038` | PCIe indirect register index |
| `mmBIF_DOORBELL_APER_EN` | `0x1501` | `0x5404` | Doorbell BAR aperture enable |
| `mmBIF_FB_EN` | `0x1524` | `0x5490` | `FB_READ_EN = 0x1` (bit 0), `FB_WRITE_EN = 0x2` (bit 1) |

### 1.2 GCA / GFX v8.0 (`include/asic_reg/gca/gfx_8_0_d.h`, `gfx_8_0_sh_mask.h`)

| Register | DWORD Offset | Byte Offset | Bitfields / Notes |
|---|---:|---:|---|
| `mmGRBM_STATUS2` | `0x2002` | `0x8008` | Secondary GRBM busy status |
| `mmGRBM_STATUS` | `0x2004` | `0x8010` | `SPI_BUSY = 1<<22`, `CP_COHERENCY_BUSY = 1<<28`, `CP_BUSY = 1<<29`, `GUI_ACTIVE = 1<<31` |
| `mmGRBM_STATUS_SE0..3` | `0x2005`, `0x2006`, `0x200E`, `0x200F` | `0x8014`..`0x803C` | Per-Shader-Engine status |
| `mmGRBM_SOFT_RESET` | `0x2008` | `0x8020` | Graphics/Compute soft reset mask |

### 1.3 OSS v3.0: SRBM, IH v3.0, SDMA0 & SDMA1 (`include/asic_reg/oss/oss_3_0_d.h`, `oss_3_0_sh_mask.h`)

| Register | DWORD Offset | Byte Offset | Bitfields / Notes |
|---|---:|---:|---|
| `mmSRBM_STATUS2` | `0x0393` | `0x0E4C` | Secondary SRBM busy status |
| `mmSRBM_STATUS` | `0x0394` | `0x0E50` | `GRBM_RQ_PENDING = 1<<5`, `VMC_BUSY = 1<<8`, `IH_BUSY = 1<<17`, `BIF_BUSY = 1<<29` |
| `mmSRBM_STATUS3` | `0x0395` | `0x0E54` | Tertiary SRBM busy status |
| `mmSRBM_SOFT_RESET` | `0x0398` | `0x0E60` | SRBM block soft reset |
| `mmIH_RB_CNTL` | `0x0E30` | `0x38C0` | `RB_ENABLE` (bit 0), `RB_SIZE` (`[5:1]`), `WPTR_WRITEBACK_ENABLE` (`1<<8`), `ENABLE_INTR` (`1<<17`), `RPTR_REARM` (`1<<21`), `WPTR_OVERFLOW_CLEAR` (`1<<31`) |
| `mmIH_RB_BASE` | `0x0E31` | `0x38C4` | IH ring base `gpu_addr >> 8` (`tonga_ih.c:123`) |
| `mmIH_RB_RPTR` | `0x0E32` | `0x38C8` | Byte read pointer in IH ring |
| `mmIH_RB_WPTR` | `0x0E33` | `0x38CC` | Byte write pointer + `RB_OVERFLOW` (`1<<0`) |
| `mmIH_RB_WPTR_ADDR_HI` / `LO` | `0x0E34` / `0x0E35` | `0x38D0` / `0x38D4` | IH `wptr` writeback GPU address (`HI` masked `& 0xFF`) |
| `mmIH_DOORBELL_RPTR` | `0x0E42` | `0x3908` | IH doorbell `OFFSET` & `ENABLE` |
| `mmSDMA0_CNTL` / `mmSDMA1_CNTL` | `0x3404` / `0x3604` | `0xD010` / `0xD810` | Engine control (`SDMA_ENGINE_REG_STRIDE = 0x200` DWORDs) |
| `mmSDMA0_F32_CNTL` / `mmSDMA1_F32_CNTL` | `0x3412` / `0x3612` | `0xD048` / `0xD848` | SDMA microcontroller halt/reset |
| `mmSDMA0_GFX_RB_CNTL` / `mmSDMA1_GFX_RB_CNTL` | `0x3480` / `0x3680` | `0xD200` / `0xDA00` | `RB_ENABLE` (bit 0), `RB_SIZE` (`[5:1]`), `RPTR_WRITEBACK_ENABLE` (`1<<12`), `RB_VMID` (`[27:24]`) |
| `mmSDMA0_GFX_RB_BASE` / `_HI` | `0x3481` / `0x3482` | `0xD204` / `0xD208` | Ring base (`+ 0x200` for SDMA1) |
| `mmSDMA0_GFX_RB_RPTR` / `_WPTR` | `0x3483` / `0x3484` | `0xD20C` / `0xD210` | Byte-addressed RPTR / WPTR (`wptr << 2`, `sdma_v3_0.c:370, 397`) |
| `mmSDMA0_GFX_IB_CNTL` / `mmSDMA1_GFX_IB_CNTL` | `0x348A` / `0x368A` | `0xD228` / `0xDA28` | IB enable & endian swap |
| `mmSDMA0_GFX_DOORBELL` / `mmSDMA1_GFX_DOORBELL` | `0x3492` / `0x3692` | `0xD248` / `0xDA48` | Doorbell aperture offset & enable (`0x1E0`, `0x1E1`) |

### 1.4 GMC v8.1 (`include/asic_reg/gmc/gmc_8_1_d.h`, `gmc_8_1_sh_mask.h`, `gmc_v8_0.c`)

| Register | DWORD Offset | Byte Offset | Notes |
|---|---:|---:|---|
| `mmVM_L2_CNTL`..`CNTL3` | `0x0500`..`0x0502` | `0x1400`..`0x1408` | L2 TLB / cache control |
| `mmVM_L2_CNTL4` | `0x0578` | `0x15E0` | TAP physical/shared/snoop request attributes |
| `mmVM_CONTEXT0_CNTL` / `CONTEXT1_CNTL` | `0x0504` / `0x0505` | `0x1410` / `0x1414` | `ENABLE_CONTEXT`, `PAGE_TABLE_DEPTH` (`[2:1]`), fault enable bits, `PAGE_TABLE_BLOCK_SIZE` (`[27:24]`) |
| `mmVM_CONTEXT0_CNTL2` / `CONTEXT1_CNTL2` | `0x050C` / `0x050D` | `0x1430` / `0x1434` | Write bit `0 = 1` (`WREG32_P(..., 1, ~1)`) clears latched fault addr/status (`gmc_v8_0.c:1317`) |
| `mmVM_CONTEXT8..15_PAGE_TABLE_BASE_ADDR` | `0x050E`..`0x0515` | `0x1438`..`0x1454` | Root PD base PFN (`pd_phys >> 12`) for VMID `8..=15` (`gmc_v8_0.c:632`) |
| `mmVM_INVALIDATE_REQUEST` | `0x051E` | `0x1478` | Bitmask `1 << vmid` triggers TLB invalidation (`gmc_v8_0.c:621`) |
| `mmVM_INVALIDATE_RESPONSE` | `0x051F` | `0x147C` | Readback confirmation (`gmc_v8_0.c:597`) |
| `mmVM_CONTEXTS_DISABLE` | `0x0535` | `0x14D4` | Per-VMID disable mask |
| `mmVM_CONTEXT1_PROTECTION_FAULT_STATUS` | `0x0537` | `0x14DC` | Fault status bitmask (see §1.5) |
| `mmVM_CONTEXT1_PROTECTION_FAULT_MCCLIENT` | `0x0539` | `0x14E4` | 4-ASCII-byte MC client block tag |
| `mmVM_CONTEXT1_PROTECTION_FAULT_ADDR` | `0x053F` | `0x14FC` | Faulting 4 KiB page frame number (`fault_va = (addr as u64) << 12`) |
| `mmVM_CONTEXT1_PROTECTION_FAULT_DEFAULT_ADDR` | `0x0547` | `0x151C` | Dummy fault redirect page PFN (`dummy_page_addr >> 12`) |
| `mmVM_CONTEXT0..7_PAGE_TABLE_BASE_ADDR` | `0x054F`..`0x0556` | `0x153C`..`0x1558` | Root PD base PFN (`pd_phys >> 12`) for VMID `0..=7` (`gmc_v8_0.c:630`) |
| `mmVM_CONTEXT0_PAGE_TABLE_START_ADDR` / `CONTEXT1` | `0x0557` / `0x0558` | `0x155C` / `0x1560` | VM start PFN (`0`) |
| `mmVM_CONTEXT0_PAGE_TABLE_END_ADDR` / `CONTEXT1` | `0x055F` / `0x0560` | `0x157C` / `0x1580` | VM end PFN (`max_pfn - 1`) |
| `mmMC_VM_FB_LOCATION` | `0x0809` | `0x2024` | GPU VRAM internal FB aperture location |

### 1.5 GMC v8 `VM_CONTEXT1_PROTECTION_FAULT_STATUS` Bit Layout

Verified in `gmc_8_1_sh_mask.h:6849-6858` and `gmc_v8_0.c:959-977, 1349-1368`:

| Bits | Mask | Field | Meaning |
|---:|---|---|---|
| `[7:0]` | `0x0000_00FF` | `PROTECTIONS` | `0x07` = valid/range/PDE0 fault; `0x08` = read; `0x10` = write; `0x20` = execute |
| `[20:12]` | `0x001F_F000` | `MEMORY_CLIENT_ID` | 9-bit GMC memory client ID (`0..=511`) |
| `[24]` | `0x0100_0000` | `MEMORY_CLIENT_RW` | `0` = Read, `1` = Write |
| `[28:25]` | `0x1E00_0000` | `VMID` | 4-bit faulting VMID (`0..=15`) |
| `[29]` | `0x2000_0000` | `ATOMIC` | `1` if fault occurred on an atomic operation |

---

## 2. SDMA v3.0 / v3.1 Packet Specification (Polaris 10)

> **Source Path Correction (Verified at `torvalds/linux@693c2e04`):**
> `drivers/gpu/drm/amd/amdgpu/sdma_v3_0.c` line 49 includes `"tonga_sdma_pkt_open.h"` (Polaris 10 uses `sdma_v3_0.c` / `sdma_v3_1_ip_block`); there is no `vi_sdma_pkt_open.h` in upstream Linux `@693c2e04`.

> **Critical Hardware Encoding Distinction (SDMA v3.0 vs v4.0):**
> Verified directly in `sdma_v3_0.c:917-921, 950, 1544-1589` vs `sdma_v4_0.c:2525, 2552`:
> - **Polaris 10 (SDMA v3.0 / v3.1)** encodes the **exact byte or DWORD count directly** in `SDMA_OP_COPY` (`byte_count`), `SDMA_OP_CONST_FILL` (`byte_count`), and `SDMA_OP_WRITE` (`dw_count`) — **NOT `count - 1`**!
> - `count - 1` encoding for `COPY`/`CONST_FILL` was only introduced on Vega10 / **SDMA v4.0** (`sdma_v4_0.c:2525, 2552`).
> - On SDMA v3.0, only `SDMA_OP_NOP` burst padding (`bits [29:16]`) uses `count - 1` (`sdma_v3_0.c:407-408, 1006`).
> - Hardware single-packet transfer cap on SDMA v3.0 is **`0x003F_FFE0` bytes** (`sdma_v3_0.c:1583, 1587`: `/* not 0x3fffff due to HW limitation */`).
> - SDMA v3.0 ring `RB_WPTR` and doorbell `0x1E0` (`SDMA0`) / `0x1E1` (`SDMA1`) are **byte-addressed** (`dwords << 2`), whereas CP/MEC rings are DWORD-addressed (`sdma_v3_0.c:391, 397`).

### Verified Packet Layouts (`tonga_sdma_pkt_open.h`, `sdma_v3_0.c`)

1. **`SDMA_OP_NOP` (`op = 0`)** — 1 DWORD single NOP (`0x0000_0000`) or `1 + extra` DWORD burst NOP (`((extra & 0x3FFF) << 16)` followed by `extra` zero DWORDs).
2. **`SDMA_OP_COPY` (`op = 1`, `SDMA_SUBOP_COPY_LINEAR = 0`)** — 7 DWORDs:
   - `DW0`: `op(1) | (sub_op(0) << 8) | (broadcast << 27)`
   - `DW1`: `byte_count` (`1..=0x3fffe0`, masked `0x003F_FFFF`)
   - `DW2`: endian swap parameter (`0` for little-endian)
   - `DW3..4`: `src_va[31:0]`, `src_va[63:32]` (40-bit Polaris VA checked)
   - `DW5..6`: `dst_va[31:0]`, `dst_va[63:32]` (40-bit Polaris VA checked)
3. **`SDMA_OP_WRITE` (`op = 2`, `SDMA_SUBOP_WRITE_LINEAR = 0`)** — `4 + dw_count` DWORDs:
   - `DW0`: `op(2) | (sub_op(0) << 8)`
   - `DW1..2`: `dst_va[31:0]`, `dst_va[63:32]` (4-byte aligned, 40-bit VA)
   - `DW3`: `dw_count` (`1..=0x003F_FFFF`)
   - `DW4..`: `dw_count` payload DWORDs
4. **`SDMA_OP_INDIRECT` (`op = 4`)** — 6 DWORDs (`sdma_v3_0.c:434-441`):
   - `DW0`: `op(4) | ((vmid & 0xF) << 16)`
   - `DW1..2`: `ib_va[31:0] & ~0x1F` (32-byte aligned), `ib_va[63:32]`
   - `DW3`: `ib_dwords` (`1..=0x000F_FFFF`, multiple of `8` DWORDs = 32B)
   - `DW4..5`: CSA address `0`, `0`
5. **`SDMA_OP_FENCE` (`op = 5`)** — 4 DWORDs (`sdma_v3_0.c:496-499`):
   - Note: `sdma_v3_0_ring_emit_fence` prepends a single `SDMA_OP_NOP` (`0x0000_0000`) as a hardware hang workaround (`sdma_v3_0.c:493`).
   - `DW0`: `op(5)`
   - `DW1..2`: `fence_va[31:0]`, `fence_va[63:32]` (4-byte aligned)
   - `DW3`: 32-bit fence sequence number
6. **`SDMA_OP_TRAP` (`op = 6`)** — 2 DWORDs (`sdma_v3_0.c:515-516`):
   - `DW0`: `op(6)`
   - `DW1`: `int_context` (28-bit field `0..=0x0FFF_FFFF`, delivered in IH v3.0 `src_data` with `VISLANDS30_IV_SRCID_SDMA_TRAP = 224`)
7. **`SDMA_OP_CONST_FILL` (`op = 11`)** — 5 DWORDs (`sdma_v3_0.c:1575-1579`):
   - `DW0`: `op(11) | (sw << 16) | (fillsize << 30)`
   - `DW1..2`: `dst_va[31:0]`, `dst_va[63:32]` (4-byte aligned)
   - `DW3`: `pattern` (`u32`)
   - `DW4`: `byte_count` (`4`-byte multiple, `4..=0x3fffe0`)

All SDMA v3.0 Indirect Buffers must be padded to a multiple of **8 DWORDs (32 bytes)** (`sdma_v3_0.c:1001`).

---

## 3. GMC v8 2-Level 40-bit GPUVM Topology (`gmc_v8_0.c`, `amdgpu_vm.h`)

- **Virtual Address Space:** 40 bits (`1 TiB`, `[0x1000..1<<40)` non-null).
- **Page Size:** 4 KiB (`GPU_PAGE_SHIFT = 12`, `GPU_PAGE_SIZE = 4096`).
- **2-Level Walk (`PAGE_TABLE_DEPTH = 1`, `PAGE_TABLE_BLOCK_SIZE = 9`):**
  - Each Page Table holds `512` (`2^9`) 64-bit PTEs, covering **`2 MiB`** (`512 * 4 KiB`).
  - `pde_index = (va >> 12) >> 9` (`21` bits on 40-bit VA -> up to `2048` PDEs cover 4 GiB, `524,288` PDEs cover 1 TiB).
  - `pte_index = (va >> 12) & 0x1FF` (`9` bits).
- **64-bit PDE Format (`gmc_v8_0.c:660-672`):**
  - `bits [63:59]`: 5-bit `block_fragment_size` (`AMDGPU_PDE_BFS`)
  - `bits [58:40]`: `0` (reserved)
  - `bits [39:12]`: 4 KiB-aligned 40-bit physical base address of the Page Table
  - `bits [11:1]`: `0` (`bits 5:1 must be 0`)
  - `bit 0`: `AMDGPU_PTE_VALID` (`1`)
- **64-bit PTE Format (`gmc_v8_0.c:648-659`, `amdgpu_vm.h:57-70`):**
  - `bits [39:12]`: 4 KiB physical page base address (`PTE_ADDR_MASK = 0x0000_00FF_FFFF_F000`)
  - `bits [11:7]`: 5-bit `AMDGPU_PTE_FRAG`
  - `bit 6`: `WRITEABLE`, `bit 5`: `READABLE`, `bit 4`: `EXECUTABLE`, `bit 2`: `SNOOPED`, `bit 1`: `SYSTEM`, `bit 0`: `VALID`.
- **TLB Invalidation & `VRAM_LOST` Recovery:**
  - Setting `MM_VM_CONTEXT<vmid>_PAGE_TABLE_BASE_ADDR` = `(pd_phys >> 12) as u32` and writing `1 << vmid` to `MM_VM_INVALIDATE_REQUEST` (`0x051E`) followed by reading `MM_VM_INVALIDATE_RESPONSE` (`0x051F`) commits updated mappings.
  - On GPU reset with `VRAM_LOST`, all VRAM-resident PDEs/PTEs are invalid and must be wiped (`clear_all_on_vram_lost`), rebuilt, and re-flushed before `RecoveryController` transitions out of `RecoveryState::VramLost`.
