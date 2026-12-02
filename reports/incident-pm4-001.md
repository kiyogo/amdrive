# Incident Report: `incident-pm4-001` — Raw Polaris 10 PM4 Compute IB VM Fault on Primary Display GPU

Date: `2026-12-03`
Device: `0000:03:00.0` — `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, Polaris 10/20 `gfx803`, driving primary desktop display via Linux `amdgpu 3.64.0`)
Git Checkpoint Prior to Experiment: `087e952` (intact on `https://github.com/kiyogo/amdrive`; uncommitted experimental `drm_dev_backend.rs` CS submit code was not pushed).

---

## 1. Timeline & Verified Kernel Evidence (`journalctl -b -1 -k`)

Boot `-1` (`dc9c6dd656a24af3a63491f441deef4a`, `2026-12-02 10:58:34 +07` to `2026-12-03 00:37:36 +07`):

```text
Dec 03 00:36:07 ngson kernel: gmc_v8_0_process_interrupt: 34 callbacks suppressed
Dec 03 00:36:07 ngson kernel: amdgpu 0000:03:00.0: GPU fault detected: 147 0x06104820
Dec 03 00:36:07 ngson kernel: amdgpu 0000:03:00.0:  Process amdrive_cuda-25 pid 301455 thread tests::mileston pid 301458
Dec 03 00:36:07 ngson kernel: amdgpu 0000:03:00.0:   VM_CONTEXT1_PROTECTION_FAULT_ADDR   0x001000C2
Dec 03 00:36:07 ngson kernel: amdgpu 0000:03:00.0:   VM_CONTEXT1_PROTECTION_FAULT_STATUS 0x0E048020
Dec 03 00:36:07 ngson kernel: amdgpu 0000:03:00.0: VM fault (0x20, vmid 7, pasid 195) at page 1048770, read from 'TC4' (0x54433400) (72)
Dec 03 00:36:09 ngson kernel: amdgpu 0000:03:00.0: Dumping IP State
Dec 03 00:36:09 ngson kernel: amdgpu 0000:03:00.0: Dumping IP State Completed
Dec 03 00:36:09 ngson kernel: amdgpu 0000:03:00.0: [drm] AMDGPU device coredump file has been created
Dec 03 00:36:09 ngson kernel: amdgpu 0000:03:00.0: ring comp_1.2.1 timeout, signaled seq=42599, emitted seq=42601
Dec 03 03 00:36:09 ngson kernel: amdgpu 0000:03:00.0:  Process gnome-shell pid 2992 thread gnome-shel:cs0 pid 3080
Dec 03 00:36:09 ngson kernel: amdgpu 0000:03:00.0: GPU reset begin!. Source:  1
Dec 03 00:36:10 ngson kernel: amdgpu: cp is busy, skip halt cp
Dec 03 00:36:10 ngson kernel: amdgpu: rlc is busy, skip halt rlc
Dec 03 00:36:10 ngson kernel: amdgpu 0000:03:00.0: BACO reset
Dec 03 00:36:10 ngson kernel: amdgpu 0000:03:00.0: GPU reset succeeded, trying to resume
Dec 03 00:36:10 ngson kernel: amdgpu 0000:03:00.0: VRAM is lost due to GPU reset!
Dec 03 00:36:10 ngson kernel: amdgpu 0000:03:00.0: GPU reset(1) succeeded!
Dec 03 00:36:10 ngson kernel: amdgpu 0000:03:00.0: [drm] device wedged, but recovered through reset
```

## 2. Classification of Kernel Findings

- **GPU VM Fault:** **CONFIRMED** (`VM_CONTEXT1_PROTECTION_FAULT_ADDR = 0x001000C2` = page `1048770` = GPU VA `0x0001_000C_2000`; `protections = 0x20`, `vmid = 7`, read from `'TC4'` / Texture Cache 4).
- **Compute Ring Timeout:** **CONFIRMED** (`ring comp_1.2.1 timeout, signaled seq=42599, emitted seq=42601`).
- **GPU Reset:** **CONFIRMED** (`BACO reset`, `VRAM is lost due to GPU reset!`, `GPU reset(1) succeeded!`).
- **Kernel Panic / Oops:** **NOT OBSERVED** (`journalctl -b -1 -k` shows no kernel panic or oops; the system rebooted at `00:37:36`, ~86s after desktop VRAM loss).
- **Secondary Storage Side-Effect:** External NTFS partition `/dev/sdc1` (`New Volume`) was mounted read-write during the reboot and subsequently reported `$Bitmap` / MFT inconsistency (`ntfs3(sdc1): ino=0, mi_enum_attr`, `Failed to read NTFS $Bitmap`). `/dev/sdc1` was left untouched to protect user data (requires Windows `chkdsk /f`); development resumed from exact verified GitHub checkpoint `087e952` on native Linux `ext4` (`/home/ngson/source/amdrive`).

## 3. Forensic Address Correlation

GPU VA assignments inside the experimental `amdrive-cuda` test run starting at `0x0001_0000_0000`:
- `code_bo` (`4 KiB`, 1 page): `0x0001_0000_0000` (page `0x100000`)
- `d_a` (`256 KiB`, 64 pages): `0x0001_0000_1000..0x0001_0004_1000` (pages `0x100001..0x100040`)
- `d_b` (`256 KiB`, 64 pages): `0x0001_0004_1000..0x0001_0008_1000` (pages `0x100041..0x100080`)
- `d_out` (`256 KiB`, 64 pages): `0x0001_0008_1000..0x0001_000C_1000` (pages `0x100081..0x1000C0`)
- `launch_bo` (`8 KiB`, 2 pages): `0x0001_000C_1000..0x0001_000C_3000`:
  - Page `0x1000C1` (`0x0001_000C_1000`): 64B `HsaDispatchPacket` + packed kernarg
  - Page `0x1000C2` (`0x0001_000C_2000`): **EXACT FAULTING PAGE (`0x001000C2`)** — PM4 IB buffer!

## 4. Confirmed Differences vs Mesa 26.0.8 RADV (`radv_amdgpu_bo.c` & `ac_cmdbuf.c`)

1. **Missing `AMDGPU_VM_PAGE_EXECUTABLE` on `launch_bo`:** Mesa `radv_amdgpu_bo.c` maps BOs with `AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_EXECUTABLE | AMDGPU_VM_PAGE_WRITEABLE`; our experimental `launch_bo` mapped `ib_va` (`0x0001_000C_2000`) without `AMDGPU_VM_PAGE_EXECUTABLE`.
2. **Asynchronous `DRM_IOCTL_AMDGPU_GEM_VA` timing / BO list synchronization:** Mesa supports explicit timeline syncobj waits (`RADEON_FLAG_VM_UPDATE_WAIT`) to guarantee page-table updates complete before execution.
3. **Exact Trigger Mechanism (`TC4` read fault `0x20` at `0x001000C2`):** **UNKNOWN** (cannot be conclusively isolated between missing `AMDGPU_VM_PAGE_EXECUTABLE`, delayed VM page-table update, or shader out-of-bounds read into page `0x1000C2` without capturing the `/sys/class/drm/card1/device/devcoredump/data` dump in an isolated test environment). Per Rule #5, no unverified cause is declared conclusive.

## 5. Mandatory Corrective & Safety Actions Enforced Immediately

1. **Rule #24 / Safe Development Mode Activated:** Raw PM4 IB submission to the primary display GPU (`0000:03:00.0`) is **PERMANENTLY DISABLED** on this host.
2. **Offline PM4 Verification:** All Polaris 10 PM4 IB construction, alignment, SH register encoding, and `amdhsa::kernel_descriptor_t` conformance are verified 100% offline against Mesa RADV & Linux `amdgpu` specifications.
3. **Safe Milestone A Execution Path:** Real RX 590 GME compute execution of compiled CUDA PTX kernels runs exclusively through the verified, official **Mesa RADV Vulkan Compute driver over Linux `amdgpu 3.64.0`** (clearly separated as Safe Milestone A Development Backend; native PM4 / `amdrive.ko` remains Milestone B gated on an isolated secondary GPU or VFIO VM).
