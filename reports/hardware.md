# Hardware Verification Report

Collected via read-only inspection on `2026-12-02` (PCI sysfs, DRM `AMDGPU_INFO_DEV_INFO`, KFD sysfs topology, and Mesa RADV Vulkan physical device query).

## Observed Target GPU

| Property | Verified Value | Evidence Source |
|---|---|---|
| PCI Slot | `0000:03:00.0` | `lspci`, `/sys/class/drm/card1/device/uevent` |
| PCI Vendor : Device | `1002:6fdf` (rev `0xe7`) | `lspci -nnk`, DRM sysfs |
| Subsystem | `1da2:e353` (Sapphire Technology Limited) | `lspci -nnk`, DRM sysfs |
| `lspci` PCI ID label | `Polaris 20 XL [Radeon RX 580 2048SP]` | `lspci -nnk` (pci.ids lookup) |
| Mesa RADV identification | `AMD Radeon RX 590 GME (RADV POLARIS10)` | `libvulkan.so.1` -> `vkGetPhysicalDeviceProperties` |
| Architecture / ISA | Polaris (VI family `130` / `0x82`), GCN 4.0, **`gfx803`** | KFD `gfx_target_version=80003`, `AMDGPU_INFO_DEV_INFO` |
| VBIOS Version | `113-4E353GU-S80` | `/sys/class/drm/card1/device/vbios_version` |
| Active Compute Units | **36 CUs** (`cu_active_number=36`, `cu_ao_mask=0x1ff01ff`) | `AMDGPU_INFO_DEV_INFO`, KFD (`4 arrays x 9 CUs`) |
| SIMD / Stream Processors | 144 SIMDs (`36 CUs x 4 SIMDs/CU`) = **2304 Stream Processors** | KFD `simd_count=144` |
| Wavefront Size | 64 lanes | KFD `wave_front_size=64` |
| Max Waves / SIMD | 10 | KFD `max_waves_per_simd=10` |
| LDS (Shared Memory) / CU | 64 KiB | KFD `lds_size_in_kb=64` |
| Max Compute Engine Clock | 1380 MHz | `AMDGPU_INFO_DEV_INFO`, KFD `max_engine_clk_fcompute=1380` |
| Max Memory Clock | 2000 MHz (256-bit GDDR5) | `AMDGPU_INFO_DEV_INFO`, KFD mem_bank 0 |
| Total VRAM | 8,589,934,592 bytes (8 GiB) | DRM sysfs `mem_info_vram_total`, KFD mem_bank 0 |
| CPU-Visible VRAM (BAR) | 268,435,456 bytes (256 MiB) | DRM sysfs `mem_info_vis_vram_total` |
| GTT Aperture | 16,233,451,520 bytes (~15.12 GiB) | DRM sysfs `mem_info_gtt_total` |
| Compute & DMA Queues | 24 CP queues, 2 SDMA engines (2 queues/engine) | KFD `num_cp_queues=24`, `num_sdma_engines=2` |
| Loaded Firmware Versions | MEC `730`, SDMA `58` | KFD `fw_version=730`, `sdma_fw_version=58` |
| Active Kernel Driver | `amdgpu` (DRM `3.64.0`, KFD `1.22`) | `DRM_IOCTL_VERSION`, `AMDKFD_IOC_GET_VERSION` |

## Critical Variant Finding (`0x6fdf` RX 590 GME vs RX 580 2048SP)

This real-hardware inspection immediately caught an important Polaris variant subtlety:

- `pci.ids` maps `1002:6fdf` to `Polaris 20 XL [Radeon RX 580 2048SP]` (which normally has 32 CUs / 2048 SPs).
- However, this physical card (`1002:6fdf` rev `0xe7`, Sapphire `1da2:e353`, VBIOS `113-4E353GU-S80`) reports **36 active CUs (144 SIMDs / 2304 SPs)** and `1380 MHz` max compute clock — the **AMD Radeon RX 590 GME** configuration (Polaris 20 full 36-CU die using PCI ID `0x6fdf`).
- **Design implication for `amdrive`**: Never hardcode CU count, clock limits, or VRAM size solely from PCI device ID. Always detect capabilities from hardware registers/topology (or DRM/KFD queries during development) and support all Polaris 10/20/30 `gfx803` PCI IDs (`0x67df`, `0x6fdf`, etc.).

## Firmware Inventory Present on Host

Compressed AMD Polaris10 firmware blobs are present in `/lib/firmware/amdgpu/polaris10_*.bin.zst` (including `pfp`, `me`, `ce`, `mec`, `mec2`, `rlc`, `mc`, `sdma`, `sdma1`, `smc`, `uvd`, `vce`). `amdrive` must **never** bundle or redistribute proprietary firmware blobs; Linux builds reference system-installed firmware legally provided by `linux-firmware`.

## Safety Boundary on This Host

- `/sys/class/drm/card1` (`0000:03:00.0`) is the **only GPU** on this machine and is actively in use (`amdgpu` refcount `145`, ~3.34 GiB VRAM used by desktop/host session).
- **Safe read-only & userspace compute operations allowed:**
  - Read-only PCI/sysfs/DRM/KFD inspection.
  - Userspace GPU compute execution through existing kernel `amdgpu` DRM / Mesa RADV Vulkan (and OpenCL once an ICD is installed) for golden reference capture and userspace development backend testing.
- **Unsafe operations BLOCKED on this host:**
  - Unloading `amdgpu` (`rmmod amdgpu`) or binding `amdrive.ko` to `0000:03:00.0`.
  - Modifying GPU clocks, voltages, fan curves, thermal limits, or flashing VBIOS.
  - Native kernel driver hardware bring-up must be executed only in a dedicated isolated test environment (secondary GPU or VFIO passthrough VM with recovery).
