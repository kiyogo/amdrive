# Hardware Specification: AMD Polaris 10 / 20 (`gfx803`, GCN 4.0)

Status: **EVIDENCE-BACKED SPECIFICATION** (derived exclusively from upstream Linux `torvalds/linux@693c2e04`, `llvm/llvm-project@2158560a`, local Linux 7.0 UAPI headers, and read-only inspection of live GPU `0000:03:00.0`).

## 1. PCI Device Identification (`CHIP_POLARIS10`)

Source: `torvalds/linux/drivers/gpu/drm/amd/amdgpu/amdgpu_drv.c` (`@693c2e04e3f1d4c59af236e1211b7b8cb165a790`).

- **PCI Vendor ID**: `0x1002` (AMD/ATI)
- **Unconditional `CHIP_POLARIS10` PCI Device IDs**:
  - `0x67C0`, `0x67C1`, `0x67C2`, `0x67C4`, `0x67C7`, `0x67C8`, `0x67C9`, `0x67CA`, `0x67CC`, `0x67CF`
  - `0x67D0`, `0x67D4`
  - `0x67DF` (standard Polaris 10 / 20 / 30: RX 470, RX 480, RX 570, RX 580, RX 590)
  - `0x6FDF` (Polaris 20 XL / RX 580 2048SP / **RX 590 GME** — observed live card `1002:6fdf` rev `0xe7`, Sapphire `1da2:e353`, 36 active CUs)
- **Revision-gated `CHIP_POLARIS10` PCI Device ID**:
  - `0x67FF` ONLY when PCI revision is `0xE3`, `0xE7`, `0xF3`, or `0xF7` (other revisions of `0x67FF` are Polaris 11 / `gfx803` Baffin, not Polaris 10).

## 2. Compute Architecture (`gfx803` / Volcanic Islands Family `130`)

Sources: Observed KFD topology (`/sys/class/kfd/kfd/topology/nodes/1/properties`), `AMDGPU_INFO_DEV_INFO`, and LLVM `AMDGPUUsage`.

| Parameter | Polaris 10 / 20 (`gfx803`) Value | Notes |
|---|---|---|
| AMDGPU Family | `AMDGPU_FAMILY_VI` (`130` / `0x82`) | Verified via `AMDGPU_INFO_DEV_INFO` |
| ISA Target | `gfx803` (`gfx_target_version = 80003`) | GCN 4.0 (ISA v8) |
| Wavefront Size | **64 lanes** | Critical divergence from NVIDIA 32-lane warp |
| Max Waves per SIMD | 10 | 40 active waves max per CU |
| SIMDs per CU | 4 | 16 VALU lanes/SIMD -> 64 SPs per CU |
| Observed Active CUs | 36 (4 Shader Engines x 1 Array x 9 CUs) | Always probe live hardware; 2048SP variants have 32 CUs |
| LDS (Shared Memory) | 64 KiB per CU | Maps to CUDA `__shared__` memory (address space 3 in LLVM AMDGPU) |
| Scratch / Private Memory | Per-lane private space | Address space 5 in LLVM AMDGPU |
| Global / Generic Memory | 64-bit flat addressing | Flat (0), Global (1), Constant (4) in LLVM AMDGPU |

## 3. GPU Virtual Memory (`gmc_v8_0` / `amdgpu_vm`)

Sources: `torvalds/linux/drivers/gpu/drm/amd/amdgpu/gmc_v8_0.c` and `amdgpu_vm.h` (`@693c2e04`).

- **Base GPU Page Size**: `4096` bytes (`AMDGPU_GPU_PAGE_SHIFT = 12`).
- **Max Virtual Address Width**: `40` bits (`1 TiB` virtual address space, `amdgpu_vm_adjust_size(adev, 64, 9, 1, 40)`).
- **Page Table Topology**: 2-level page table (1 root Page Directory + 1 level of Page Tables; 9-bit page block size default = 512 entries = 2 MiB per PT block).
- **Verified PTE / PDE Flag Bits**:
  - `AMDGPU_PTE_VALID = 1 << 0`
  - `AMDGPU_PTE_SYSTEM = 1 << 1` (GTT / host system memory backing; 0 = local VRAM)
  - `AMDGPU_PTE_SNOOPED = 1 << 2` (PCIe cache-coherent snoop)
  - `AMDGPU_PTE_EXECUTABLE = 1 << 4` (required for GPU shader/kernel code pages)
  - `AMDGPU_PTE_READABLE = 1 << 5`
  - `AMDGPU_PTE_WRITEABLE = 1 << 6`
  - `AMDGPU_PTE_FRAG(x) = ((x & 0x1f) << 7)` (hardware TLB fragment size hint)

## 4. PM4 Type-3 Compute Command Packets (`vid.h`)

Source: `torvalds/linux/drivers/gpu/drm/amd/amdgpu/vid.h` (`@693c2e04`).

- **Packet Header Encoding (`PACKET3(op, count)`)**:
  - Bits `[31:30]` = `3` (`PACKET_TYPE3`)
  - Bits `[29:16]` = `count` (number of DWORD payloads minus 1, i.e., `n_dwords - 1`, masked to 14 bits)
  - Bits `[15:8]` = `op` (8-bit opcode)
  - Bits `[7:0]` = `0` (or predicate/shader-type bit 1 = `1` for compute shader type on GFX/Compute rings)
- **Verified Core Compute Opcodes**:
  - `PACKET3_NOP = 0x10`
  - `PACKET3_DISPATCH_DIRECT = 0x15` (4 payload DWORDs: `dim_x`, `dim_y`, `dim_z`, `dispatch_initiator`)
  - `PACKET3_DISPATCH_INDIRECT = 0x16`
  - `PACKET3_WRITE_DATA = 0x37`
  - `PACKET3_WAIT_REG_MEM = 0x3C`
  - `PACKET3_INDIRECT_BUFFER = 0x3F`
  - `PACKET3_EVENT_WRITE = 0x46`
  - `PACKET3_RELEASE_MEM = 0x49`
  - `PACKET3_ACQUIRE_MEM = 0x58`
  - `PACKET3_SET_SH_REG = 0x76` (SH register base `0x2c00`..`0x3000`)

## 5. AMDGPU ELF Code Object Format (`gfx803`)

Source: `llvm/llvm-project/llvm/include/llvm/BinaryFormat/ELF.h` (`@2158560a`) & `AMDGPUUsage.html`.

- **Target Triple**: `amdgcn-amd-amdhsa`
- **Target CPU**: `gfx803`
- **ELF Header Constants**:
  - `e_machine`: `EM_AMDGPU = 224` (`0xE0`)
  - `EI_OSABI`: `ELFOSABI_AMDGPU_HSA = 64` (`0x40`)
  - `EI_ABIVERSION`: `ELFABIVERSION_AMDGPU_HSA_V3 = 1`, `V4 = 2`, `V5 = 3`, `V6 = 4`
  - `e_flags & EF_AMDGPU_MACH`: `EF_AMDGPU_MACH_AMDGCN_GFX803 = 0x2a`
- **LLVM Address Space Map for `amdgcn-amd-amdhsa`**:
  - `addrspace(0)`: Flat (Generic)
  - `addrspace(1)`: Global (VRAM / GTT)
  - `addrspace(3)`: Local (LDS / CUDA `__shared__`)
  - `addrspace(4)`: Constant
  - `addrspace(5)`: Private (Scratch / CUDA `.local`)

## 6. Open Unknowns / Pending Evidence

- Exact MEC (`gfx_v8_0` / `kfd_mqd_manager_vi`) MQD memory layout and doorbell aperture offsets for bare-metal KFD/kernel submission (Phase 5 research task).
- Exact SDMA v3 (`sdma_v3_0.c`) linear copy and constant-fill packet encodings for native DMA engine bring-up (Phase 5 research task).
- Full interrupt ring (`tonga_ih.c`) IV entry decoding for native IRQ delivery (Phase 5 research task).
