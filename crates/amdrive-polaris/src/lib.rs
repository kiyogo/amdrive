#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

//! AMD Polaris 10 / 20 (`gfx803`, GCN 4.0) Hardware Abstraction Layer.
//!
//! Every hardware constant in this crate is backed by verified upstream sources
//! listed in `reverse-engineering/hardware-specifications/polaris10-gfx803.md`:
//! - `torvalds/linux@693c2e04`: `amdgpu_drv.c`, `gmc_v8_0.c`, `amdgpu_vm.h`, `vid.h`
//! - `llvm/llvm-project@2158560a`: `ELF.h` (`EF_AMDGPU_MACH_AMDGCN_GFX803 = 0x2a`)

pub mod bo;
pub mod fence;
pub mod gpuvm;
pub mod ih;
pub mod lifecycle;
pub mod mmio;
pub mod pci;
pub mod pm4;
pub mod pm4_validator;
pub mod queue;
pub mod recovery;
pub mod ring;
pub mod scheduler;
pub mod sdma;
pub mod sync;
pub mod ucode;
pub mod vm;

use amdrive_core::{
    DeviceCapabilities, DriverError, DriverResult, GpuArchitecture, GpuHal, GpuVa, IsaTarget,
    PciId, PhysAddr,
};

/// Polaris 10 / 20 Hardware Abstraction Layer instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolarisHal {
    caps: DeviceCapabilities,
}

impl PolarisHal {
    /// Creates a Polaris HAL instance after validating that `caps` matches a
    /// supported Polaris 10/20 (`gfx803`) PCI ID and valid hardware invariants.
    pub fn new(caps: DeviceCapabilities) -> DriverResult<Self> {
        if !pci::is_polaris10_pci(caps.pci) {
            return Err(DriverError::UnsupportedDevice);
        }
        if caps.architecture != GpuArchitecture::PolarisGcn4 || caps.isa != IsaTarget::Gfx803 {
            return Err(DriverError::UnsupportedDevice);
        }
        if caps.compute_units == 0
            || caps.wavefront_size != 64
            || caps.page_size_bytes != vm::GPU_PAGE_SIZE as u32
            || caps.vm_address_bits == 0
            || caps.vm_address_bits > vm::POLARIS_MAX_VA_BITS
        {
            return Err(DriverError::InvalidArgument);
        }
        Ok(Self { caps })
    }

    /// Computes how many GCN 64-lane wavefronts are required for a CUDA block
    /// of `(block_x, block_y, block_z)` threads on `gfx803`.
    ///
    /// Explicitly accounts for the NVIDIA warp-32 vs AMD GCN wavefront-64
    /// difference (`ceil(threads_per_block / 64)`).
    pub fn wavefronts_per_block(block_x: u32, block_y: u32, block_z: u32) -> DriverResult<u32> {
        let xy = block_x
            .checked_mul(block_y)
            .ok_or(DriverError::InvalidArgument)?;
        let threads = xy
            .checked_mul(block_z)
            .ok_or(DriverError::InvalidArgument)?;
        if threads == 0 || threads > 1024 {
            return Err(DriverError::InvalidArgument);
        }
        Ok(threads.div_ceil(64))
    }
}

impl GpuHal for PolarisHal {
    fn capabilities(&self) -> &DeviceCapabilities {
        &self.caps
    }

    fn is_supported_pci(&self, pci: PciId) -> bool {
        pci::is_polaris10_pci(pci)
    }

    fn validate_va_range(&self, base: GpuVa, len: u64) -> DriverResult<()> {
        vm::validate_va_range(base, len, self.caps.vm_address_bits)
    }

    fn encode_pte(
        &self,
        phys: PhysAddr,
        readable: bool,
        writable: bool,
        executable: bool,
        system_memory: bool,
    ) -> DriverResult<u64> {
        let mut flags = vm::PteFlags::VALID;
        if system_memory {
            flags = flags.with(vm::PteFlags::SYSTEM).with(vm::PteFlags::SNOOPED);
        }
        if readable {
            flags = flags.with(vm::PteFlags::READABLE);
        }
        if writable {
            flags = flags.with(vm::PteFlags::WRITEABLE);
        }
        if executable {
            flags = flags.with(vm::PteFlags::EXECUTABLE);
        }
        vm::encode_pte(phys, flags, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amdrive_core::device::AMD_PCI_VENDOR_ID;

    fn rx590_gme_caps() -> DeviceCapabilities {
        DeviceCapabilities {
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
        }
    }

    #[test]
    fn polaris_hal_accepts_observed_rx590_gme() {
        let hal = PolarisHal::new(rx590_gme_caps()).expect("RX 590 GME must be accepted");
        assert_eq!(hal.capabilities().compute_units, 36);
        assert!(hal.validate_va_range(GpuVa::new(0x10000), 4096).is_ok());
        assert_eq!(
            hal.validate_va_range(GpuVa::new(1u64 << 40), 4096),
            Err(DriverError::OutOfBounds)
        );
    }

    #[test]
    fn wavefront_calculation_respects_wave64() {
        assert_eq!(PolarisHal::wavefronts_per_block(32, 1, 1), Ok(1));
        assert_eq!(PolarisHal::wavefronts_per_block(64, 1, 1), Ok(1));
        assert_eq!(PolarisHal::wavefronts_per_block(65, 1, 1), Ok(2));
        assert_eq!(PolarisHal::wavefronts_per_block(256, 1, 1), Ok(4));
        assert_eq!(PolarisHal::wavefronts_per_block(1024, 1, 1), Ok(16));
        assert_eq!(
            PolarisHal::wavefronts_per_block(0, 1, 1),
            Err(DriverError::InvalidArgument)
        );
        assert_eq!(
            PolarisHal::wavefronts_per_block(1025, 1, 1),
            Err(DriverError::InvalidArgument)
        );
    }
}
