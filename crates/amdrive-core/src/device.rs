//! Device model, hardware capabilities, verification states, and HAL trait.

use crate::address::{GpuVa, PhysAddr};
use crate::error::DriverResult;

/// AMD PCI vendor ID (`0x1002`).
pub const AMD_PCI_VENDOR_ID: u16 = 0x1002;

/// PCI device identification tuple.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PciId {
    pub vendor_id: u16,
    pub device_id: u16,
    pub revision_id: u8,
    pub subsystem_vendor_id: u16,
    pub subsystem_device_id: u16,
}

/// AMD GPU architecture family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuArchitecture {
    /// GCN 4.0 / Volcanic Islands (Polaris 10/11/20, `gfx803`).
    PolarisGcn4,
    /// GCN 5.0 / Vega 10 (`gfx900`).
    VegaGcn5,
    /// GCN 5.1 / Vega 20 (`gfx906`).
    Vega20Gcn51,
    /// RDNA 2 / Navi 2x (`gfx1030`).
    Rdna2,
    /// RDNA 3 / Navi 3x (`gfx1100`).
    Rdna3,
    Unknown,
}

/// AMD ISA target identifier.
///
/// ELF `e_flags` machine codes are verified verbatim against
/// `llvm/llvm-project@2158560ac7fe8ad97dd59ac845a3cc74da0be4d5`
/// (`llvm/include/llvm/BinaryFormat/ELF.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IsaTarget {
    Gfx803,
    Gfx900,
    Gfx906,
    Gfx1030,
    Gfx1100,
}

impl IsaTarget {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gfx803 => "gfx803",
            Self::Gfx900 => "gfx900",
            Self::Gfx906 => "gfx906",
            Self::Gfx1030 => "gfx1030",
            Self::Gfx1100 => "gfx1100",
        }
    }

    /// Parses a canonical LLVM AMDGPU target string (e.g. `"gfx803"`, `"gfx1100"`).
    pub fn from_llvm_target(name: &str) -> Option<Self> {
        match name {
            "gfx803" => Some(Self::Gfx803),
            "gfx900" => Some(Self::Gfx900),
            "gfx906" => Some(Self::Gfx906),
            "gfx1030" => Some(Self::Gfx1030),
            "gfx1100" => Some(Self::Gfx1100),
            _ => None,
        }
    }

    /// LLVM ELF `e_flags` machine code from `llvm/include/llvm/BinaryFormat/ELF.h`.
    #[inline]
    pub const fn elf_mach_flag(self) -> u32 {
        match self {
            Self::Gfx803 => 0x2a,
            Self::Gfx900 => 0x2c,
            Self::Gfx906 => 0x2f,
            Self::Gfx1030 => 0x36,
            Self::Gfx1100 => 0x41,
        }
    }

    /// Default physical hardware wavefront width (64 on GCN/Vega; 32 on RDNA2/RDNA3).
    #[inline]
    pub const fn wavefront_size(self) -> u32 {
        match self {
            Self::Gfx803 | Self::Gfx900 | Self::Gfx906 => 64,
            Self::Gfx1030 | Self::Gfx1100 => 32,
        }
    }

    /// Returns the architecture family for this ISA target.
    #[inline]
    pub const fn architecture(self) -> GpuArchitecture {
        match self {
            Self::Gfx803 => GpuArchitecture::PolarisGcn4,
            Self::Gfx900 => GpuArchitecture::VegaGcn5,
            Self::Gfx906 => GpuArchitecture::Vega20Gcn51,
            Self::Gfx1030 => GpuArchitecture::Rdna2,
            Self::Gfx1100 => GpuArchitecture::Rdna3,
        }
    }
}

/// Memory placement domain on an AMD GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryDomain {
    /// Dedicated device VRAM (GDDR5 on Polaris).
    Vram,
    /// CPU-visible aperture within VRAM (256 MiB BAR on standard Polaris).
    VisibleVram,
    /// Graphics Translation Table (host system memory mapped into GPUVM).
    Gtt,
}

/// Describes a contiguous GPU memory region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryRegion {
    pub domain: MemoryDomain,
    pub base: PhysAddr,
    pub size_bytes: u64,
}

/// Hardware capabilities probed from real device registers / topology.
///
/// Never hardcode CU counts or VRAM capacities solely from PCI device IDs;
/// e.g. `1002:6fdf` exists as both 32-CU (RX 580 2048SP) and 36-CU (RX 590 GME).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub pci: PciId,
    pub architecture: GpuArchitecture,
    pub isa: IsaTarget,
    pub compute_units: u32,
    pub shader_engines: u32,
    pub simds_per_cu: u32,
    pub wavefront_size: u32,
    pub max_waves_per_simd: u32,
    pub lds_bytes_per_cu: u32,
    pub vram_total_bytes: u64,
    pub vis_vram_bytes: u64,
    pub gtt_total_bytes: u64,
    pub max_engine_clock_mhz: u32,
    pub max_memory_clock_mhz: u32,
    pub vm_address_bits: u8,
    pub page_size_bytes: u32,
    pub num_cp_queues: u32,
    pub num_sdma_engines: u32,
}

impl DeviceCapabilities {
    /// Total stream processors (`compute_units * simds_per_cu * 16` on GCN 4.0).
    #[inline]
    pub const fn stream_processors(&self) -> u32 {
        self.compute_units * self.simds_per_cu * 16
    }

    /// Maximum virtual address space size in bytes (`1 << vm_address_bits`).
    #[inline]
    pub const fn vm_size_bytes(&self) -> u64 {
        if self.vm_address_bits >= 64 {
            u64::MAX
        } else {
            1u64 << self.vm_address_bits
        }
    }
}

/// Honest subsystem/feature/architecture verification status taxonomy (AGENTS.md §5 & Phase V §21).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VerificationStatus {
    NotStarted,
    Researching,
    Specified,
    Implemented,
    BuildPass,
    UnitPass,
    OraclePass,
    DifferentialPass,
    /// Verified on real physical AMD GPU hardware via the Track A Mesa RADV Vulkan backend.
    VulkanHardwareVerified,
    HardwarePass,
    /// Specification-backed profile only; NEVER tested on physical hardware.
    Unverified,
    Blocked,
    Failed,
}

impl VerificationStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotStarted => "NOT_STARTED",
            Self::Researching => "RESEARCHING",
            Self::Specified => "SPECIFIED",
            Self::Implemented => "IMPLEMENTED",
            Self::BuildPass => "BUILD_PASS",
            Self::UnitPass => "UNIT_PASS",
            Self::OraclePass => "ORACLE_PASS",
            Self::DifferentialPass => "DIFFERENTIAL_PASS",
            Self::VulkanHardwareVerified => "VULKAN_HARDWARE_VERIFIED",
            Self::HardwarePass => "HARDWARE_PASS",
            Self::Unverified => "UNVERIFIED",
            Self::Blocked => "BLOCKED",
            Self::Failed => "FAILED",
        }
    }

    /// Returns `true` iff this status represents real physical GPU hardware verification.
    #[inline]
    pub const fn is_hardware_verified(self) -> bool {
        matches!(self, Self::VulkanHardwareVerified | Self::HardwarePass)
    }
}

/// Architecture-agnostic Hardware Abstraction Layer trait.
///
/// Higher layers (CUDA Driver API, Runtime, Compiler) interact with GPUs
/// exclusively through HAL abstractions rather than Polaris register details.
pub trait GpuHal {
    fn capabilities(&self) -> &DeviceCapabilities;
    fn is_supported_pci(&self, pci: PciId) -> bool;
    fn validate_va_range(&self, base: GpuVa, len: u64) -> DriverResult<()>;
    fn encode_pte(
        &self,
        phys: PhysAddr,
        readable: bool,
        writable: bool,
        executable: bool,
        system_memory: bool,
    ) -> DriverResult<u64>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rx590_gme_capabilities_math() {
        let caps = DeviceCapabilities {
            pci: PciId {
                vendor_id: AMD_PCI_VENDOR_ID,
                device_id: 0x6fdf,
                revision_id: 0xe7,
                subsystem_vendor_id: 0x1da2,
                subsystem_device_id: 0xe353,
            },
            architecture: GpuArchitecture::PolarisGcn4,
            isa: IsaTarget::Gfx803,
            compute_units: 36,
            shader_engines: 4,
            simds_per_cu: 4,
            wavefront_size: 64,
            max_waves_per_simd: 10,
            lds_bytes_per_cu: 65_536,
            vram_total_bytes: 8 * 1024 * 1024 * 1024,
            vis_vram_bytes: 256 * 1024 * 1024,
            gtt_total_bytes: 16_233_451_520,
            max_engine_clock_mhz: 1380,
            max_memory_clock_mhz: 2000,
            vm_address_bits: 40,
            page_size_bytes: 4096,
            num_cp_queues: 24,
            num_sdma_engines: 2,
        };
        assert_eq!(caps.stream_processors(), 2304);
        assert_eq!(caps.vm_size_bytes(), 1u64 << 40);
        assert_eq!(caps.isa.elf_mach_flag(), 0x2a);
    }
}
