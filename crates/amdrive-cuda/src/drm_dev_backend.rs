#![allow(dead_code)]
//! **DEVELOPMENT BACKEND (Non-Final)**: Linux AMDGPU DRM (`/dev/dri/renderD128`)
//! VRAM Buffer Object allocator and live Polaris hardware discovery.
//!
//! Per project architecture Section 3, this backend uses the host's stock Linux
//! `amdgpu` kernel driver strictly as a **development backend** to verify real
//! RX 590 GME VRAM allocation, mapping, and differential memory parity while
//! the native `amdrive.ko` kernel driver (Phases 4–5) is developed independently.
//!
//! Verified UAPI definitions from `/usr/include/drm/amdgpu_drm.h` & `/usr/include/drm/drm.h`:
//! - `DRM_IOCTL_AMDGPU_GEM_CREATE = _IOWR('d', 0x40, union drm_amdgpu_gem_create [32B])`
//! - `DRM_IOCTL_AMDGPU_GEM_MMAP   = _IOWR('d', 0x41, union drm_amdgpu_gem_mmap [8B])`
//! - `DRM_IOCTL_GEM_CLOSE         = _IOW ('d', 0x09, struct drm_gem_close [8B])`

use amdrive_core::{DeviceCapabilities, GpuArchitecture, IsaTarget, PciId};
use amdrive_polaris::pci::classify_polaris10;
use std::ffi::{c_int, c_ulong, c_void};
use std::fs::{self, File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr;

const AMDGPU_GEM_DOMAIN_GTT: u64 = 0x2;
const AMDGPU_GEM_DOMAIN_VRAM: u64 = 0x4;
const AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED: u64 = 1 << 0;
const AMDGPU_GEM_CREATE_VRAM_CLEARED: u64 = 1 << 3;

const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;
const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

// Linux x86_64 _IOC(dir, type, nr, size)
const fn ioc(dir: u64, ty: u8, nr: u8, size: usize) -> c_ulong {
    ((dir << 30) | ((size as u64) << 16) | ((ty as u64) << 8) | (nr as u64)) as c_ulong
}

const DRM_IOCTL_GEM_CLOSE: c_ulong = ioc(1, b'd', 0x09, std::mem::size_of::<DrmGemClose>());
const DRM_IOCTL_AMDGPU_GEM_CREATE: c_ulong =
    ioc(3, b'd', 0x40, std::mem::size_of::<DrmAmdgpuGemCreate>());
const DRM_IOCTL_AMDGPU_GEM_MMAP: c_ulong =
    ioc(3, b'd', 0x41, std::mem::size_of::<DrmAmdgpuGemMmap>());

#[repr(C)]
#[derive(Clone, Copy)]
struct DrmGemClose {
    handle: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DrmAmdgpuGemCreateIn {
    bo_size: u64,
    alignment: u64,
    domains: u64,
    domain_flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DrmAmdgpuGemCreateOut {
    handle: u32,
    _pad: u32,
}

#[repr(C)]
union DrmAmdgpuGemCreate {
    input: DrmAmdgpuGemCreateIn,
    output: DrmAmdgpuGemCreateOut,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DrmAmdgpuGemMmapIn {
    handle: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DrmAmdgpuGemMmapOut {
    addr_ptr: u64,
}

#[repr(C)]
union DrmAmdgpuGemMmap {
    input: DrmAmdgpuGemMmapIn,
    output: DrmAmdgpuGemMmapOut,
}

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

/// Real GPU Buffer Object backed by Linux AMDGPU DRM VRAM/GTT on the physical Polaris GPU.
#[derive(Debug)]
pub(crate) struct DrmBufferObject {
    gem_handle: u32,
    mapped_ptr: *mut u8,
    mapped_len: usize,
    requested_len: usize,
}

// SAFETY: `DrmBufferObject` is accessed exclusively while holding the global runtime Mutex.
unsafe impl Send for DrmBufferObject {}

impl DrmBufferObject {
    pub(crate) fn requested_len(&self) -> usize {
        self.requested_len
    }

    pub(crate) fn write_bytes(&mut self, offset: usize, src: &[u8]) -> Result<(), ()> {
        let end = offset.checked_add(src.len()).ok_or(())?;
        if end > self.requested_len {
            return Err(());
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `mapped_ptr` is a valid `MAP_SHARED` mapping of `mapped_len >= requested_len`
        // bytes on an open AMDGPU GEM BO, and `offset + src.len() <= requested_len`.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.mapped_ptr.add(offset), src.len());
        }
        Ok(())
    }

    pub(crate) fn read_bytes(&self, offset: usize, dst: &mut [u8]) -> Result<(), ()> {
        let end = offset.checked_add(dst.len()).ok_or(())?;
        if end > self.requested_len {
            return Err(());
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `mapped_ptr` is valid for `mapped_len >= requested_len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(self.mapped_ptr.add(offset), dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    pub(crate) fn memset_u8(&mut self, offset: usize, val: u8, count: usize) -> Result<(), ()> {
        let end = offset.checked_add(count).ok_or(())?;
        if end > self.requested_len {
            return Err(());
        }
        if count == 0 {
            return Ok(());
        }
        // SAFETY: `[mapped_ptr + offset .. +count)` is strictly within the mapped BO.
        unsafe {
            ptr::write_bytes(self.mapped_ptr.add(offset), val, count);
        }
        Ok(())
    }

    pub(crate) fn close_with_fd(self, drm_fd: c_int) {
        // SAFETY: `mapped_ptr` was returned by `mmap` with length `mapped_len`.
        unsafe {
            munmap(self.mapped_ptr.cast::<c_void>(), self.mapped_len);
        }
        let mut req = DrmGemClose {
            handle: self.gem_handle,
            pad: 0,
        };
        // SAFETY: `drm_fd` is the owning open DRM render node fd and `req` matches `struct drm_gem_close`.
        unsafe {
            ioctl(drm_fd, DRM_IOCTL_GEM_CLOSE, &mut req);
        }
    }
}

/// Explicitly marked development backend using `/dev/dri/renderD128` (`amdgpu`).
#[derive(Debug)]
pub(crate) struct DevelopmentAmdgpuDrmBackend {
    render_file: File,
}

impl DevelopmentAmdgpuDrmBackend {
    pub(crate) fn open(render_node_path: &str) -> Result<Self, std::io::Error> {
        let render_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(render_node_path)?;
        Ok(Self { render_file })
    }

    pub(crate) fn raw_fd(&self) -> c_int {
        self.render_file.as_raw_fd()
    }

    /// Allocates a real CPU-accessible VRAM (falling back to GTT if visible VRAM
    /// is full) GEM Buffer Object on the physical AMD Polaris GPU.
    pub(crate) fn alloc_bo(&self, requested_len: usize) -> Result<DrmBufferObject, ()> {
        if requested_len == 0 {
            return Err(());
        }
        let mapped_len = (requested_len + 4095) & !4095;
        let mut create = DrmAmdgpuGemCreate {
            input: DrmAmdgpuGemCreateIn {
                bo_size: mapped_len as u64,
                alignment: 4096,
                domains: AMDGPU_GEM_DOMAIN_VRAM | AMDGPU_GEM_DOMAIN_GTT,
                domain_flags: AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED
                    | AMDGPU_GEM_CREATE_VRAM_CLEARED,
            },
        };
        // SAFETY: `render_file` is an open AMDGPU DRM fd; `create` matches `union drm_amdgpu_gem_create`.
        let rc = unsafe { ioctl(self.raw_fd(), DRM_IOCTL_AMDGPU_GEM_CREATE, &mut create) };
        if rc != 0 {
            return Err(());
        }
        // SAFETY: On rc == 0, the kernel wrote `output.handle`.
        let handle = unsafe { create.output.handle };

        let mut mmap_req = DrmAmdgpuGemMmap {
            input: DrmAmdgpuGemMmapIn { handle, _pad: 0 },
        };
        // SAFETY: `handle` is a valid GEM handle owned by `render_file`.
        let mrc = unsafe { ioctl(self.raw_fd(), DRM_IOCTL_AMDGPU_GEM_MMAP, &mut mmap_req) };
        if mrc != 0 {
            let mut close = DrmGemClose { handle, pad: 0 };
            unsafe { ioctl(self.raw_fd(), DRM_IOCTL_GEM_CLOSE, &mut close) };
            return Err(());
        }
        // SAFETY: On mrc == 0, the kernel populated `output.addr_ptr` (mmap byte offset).
        let mmap_offset = unsafe { mmap_req.output.addr_ptr };

        // SAFETY: Mapping the GEM BO using the kernel-provided mmap offset on `render_file`.
        let ptr = unsafe {
            mmap(
                ptr::null_mut(),
                mapped_len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                self.raw_fd(),
                mmap_offset as i64,
            )
        };
        if ptr.is_null() || ptr == MAP_FAILED {
            let mut close = DrmGemClose { handle, pad: 0 };
            unsafe { ioctl(self.raw_fd(), DRM_IOCTL_GEM_CLOSE, &mut close) };
            return Err(());
        }

        Ok(DrmBufferObject {
            gem_handle: handle,
            mapped_ptr: ptr.cast::<u8>(),
            mapped_len,
            requested_len,
        })
    }
}

/// Discovered live Polaris GPU entry with read-only sysfs & KFD metadata.
#[derive(Clone, Debug)]
pub(crate) struct DiscoveredPolarisDevice {
    pub(crate) name: String,
    pub(crate) render_node: String,
    pub(crate) pci_domain: i32,
    pub(crate) pci_bus: i32,
    pub(crate) pci_device: i32,
    pub(crate) caps: DeviceCapabilities,
}

fn read_hex_u16(path: &Path) -> Option<u16> {
    u16::from_str_radix(
        fs::read_to_string(path)
            .ok()?
            .trim()
            .trim_start_matches("0x"),
        16,
    )
    .ok()
}

fn read_hex_u8(path: &Path) -> Option<u8> {
    u8::from_str_radix(
        fs::read_to_string(path)
            .ok()?
            .trim()
            .trim_start_matches("0x"),
        16,
    )
    .ok()
}

fn read_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn parse_pci_slot(uevent: &str) -> (i32, i32, i32) {
    for line in uevent.lines() {
        if let Some(slot) = line.strip_prefix("PCI_SLOT_NAME=") {
            let parts: Vec<&str> = slot.split([':', '.']).collect();
            if parts.len() >= 3 {
                let dom = i32::from_str_radix(parts[0], 16).unwrap_or(0);
                let bus = i32::from_str_radix(parts[1], 16).unwrap_or(0);
                let dev = i32::from_str_radix(parts[2], 16).unwrap_or(0);
                return (dom, bus, dev);
            }
        }
    }
    (0, 0, 0)
}

fn read_kfd_polaris_props(device_id: u16) -> Option<(u32, u32, u32, u32, u32, u32)> {
    let nodes = fs::read_dir("/sys/class/kfd/kfd/topology/nodes").ok()?;
    for entry in nodes.flatten() {
        let props = match fs::read_to_string(entry.path().join("properties")) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let mut dev_id = 0u32;
        let mut simd_count = 0u32;
        let mut simd_per_cu = 4u32;
        let mut lds_kb = 64u32;
        let mut max_clk = 1380u32;
        let mut arrays = 4u32;
        let mut render_minor = 128u32;
        for line in props.lines() {
            let mut it = line.split_whitespace();
            let (Some(k), Some(v)) = (it.next(), it.next()) else {
                continue;
            };
            let Ok(num) = v.parse::<u32>() else {
                continue;
            };
            match k {
                "device_id" => dev_id = num,
                "simd_count" => simd_count = num,
                "simd_per_cu" => simd_per_cu = num.max(1),
                "lds_size_in_kb" => lds_kb = num,
                "max_engine_clk_fcompute" => max_clk = num,
                "array_count" => arrays = num,
                "drm_render_minor" => render_minor = num,
                _ => {}
            }
        }
        if dev_id == u32::from(device_id) && simd_count > 0 {
            let cus = simd_count / simd_per_cu;
            return Some((
                cus,
                arrays,
                simd_per_cu,
                lds_kb * 1024,
                max_clk,
                render_minor,
            ));
        }
    }
    None
}

/// Discovers real AMD Polaris 10/20 (`gfx803`) GPUs via read-only Linux sysfs/KFD.
pub(crate) fn discover_polaris_devices() -> Vec<DiscoveredPolarisDevice> {
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return found;
    };
    let mut cards: Vec<String> = entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("card") && !n.contains('-'))
        .collect();
    cards.sort();

    for card in cards {
        let dev = Path::new("/sys/class/drm").join(&card).join("device");
        let (Some(vendor_id), Some(device_id)) = (
            read_hex_u16(&dev.join("vendor")),
            read_hex_u16(&dev.join("device")),
        ) else {
            continue;
        };
        let revision_id = read_hex_u8(&dev.join("revision")).unwrap_or(0);
        let subsystem_vendor_id = read_hex_u16(&dev.join("subsystem_vendor")).unwrap_or(0);
        let subsystem_device_id = read_hex_u16(&dev.join("subsystem_device")).unwrap_or(0);
        let pci = PciId {
            vendor_id,
            device_id,
            revision_id,
            subsystem_vendor_id,
            subsystem_device_id,
        };
        if classify_polaris10(pci).is_none() {
            continue;
        }

        let vram_total_bytes = read_u64(&dev.join("mem_info_vram_total")).unwrap_or(0);
        let vis_vram_bytes = read_u64(&dev.join("mem_info_vis_vram_total")).unwrap_or(0);
        let gtt_total_bytes = read_u64(&dev.join("mem_info_gtt_total")).unwrap_or(0);
        let uevent = fs::read_to_string(dev.join("uevent")).unwrap_or_default();
        let (pci_domain, pci_bus, pci_device) = parse_pci_slot(&uevent);

        let (
            compute_units,
            shader_engines,
            simds_per_cu,
            lds_bytes_per_cu,
            max_engine_clock_mhz,
            render_minor,
        ) = read_kfd_polaris_props(device_id).unwrap_or((36, 4, 4, 65_536, 1380, 128));

        let name = if device_id == 0x6FDF && compute_units == 36 {
            "AMD Radeon RX 590 GME (amdrive gfx803)".to_string()
        } else {
            format!("AMD Radeon Polaris10 {device_id:04x} (amdrive gfx803)")
        };

        found.push(DiscoveredPolarisDevice {
            name,
            render_node: format!("/dev/dri/renderD{render_minor}"),
            pci_domain,
            pci_bus,
            pci_device,
            caps: DeviceCapabilities {
                pci,
                architecture: GpuArchitecture::PolarisGcn4,
                isa: IsaTarget::Gfx803,
                compute_units,
                shader_engines,
                simds_per_cu,
                wavefront_size: 64,
                max_waves_per_simd: 10,
                lds_bytes_per_cu,
                vram_total_bytes,
                vis_vram_bytes,
                gtt_total_bytes,
                max_engine_clock_mhz,
                max_memory_clock_mhz: 2000,
                vm_address_bits: 40,
                page_size_bytes: 4096,
                num_cp_queues: 24,
                num_sdma_engines: 2,
            },
        });
    }
    found
}
