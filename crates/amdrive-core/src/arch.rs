//! Capability-driven AMD GPU Architecture Profiles & Static Registry (`#![no_std]`).
//!
//! Explicitly separates:
//! - Physical hardware wavefront size (`64` on GCN 4/5, `32` default / dual-mode on RDNA 2/3)
//!   vs. virtual CUDA warp size (`32`),
//! - Hardware dtype support (`fp16`, `bf16`, `fp64`, `dp4a_hw` / `v_dot4_i32_i8`, `wmma_hw`),
//! - Hardware atomic capabilities, LDS capacity & allocation granularity, workgroup limits,
//! - LLVM AMDGPU target strings and ELF machine codes,
//! - Memory / GPUVM / sparse VMM capabilities, and
//! - Honest hardware verification status (`VulkanHardwareVerified`, `Blocked`, `Unverified`).
//!
//! Every hardware constant in this module is derived from pinned upstream repositories
//! recorded in `reference/manifest.toml`:
//! - `llvm/llvm-project@2158560ac7fe8ad97dd59ac845a3cc74da0be4d5`
//!   (`llvm/include/llvm/BinaryFormat/ELF.h`, `llvm/lib/Target/AMDGPU/GCNProcessors.td`,
//!   `llvm/lib/Target/AMDGPU/GCNFeatures.td`)
//! - `torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790`
//!   (`drivers/gpu/drm/amd/amdgpu/gmc_v{8,9,10,11}_0.c`, `amdgpu_drv.c`)
//! - `mesa/mesa@111f037ed505dd4a3676ea050036468902b27e2f`
//!   (`src/amd/common/ac_gpu_info.c`)
//!
//! **Honesty invariant:** Only `gfx803` (Polaris 10/20, RX 590 GME) has been verified on real
//! physical GPU hardware via Track A (Mesa RADV Vulkan). Track B native kernel driver bind is
//! `Blocked` on the single-GPU host. `gfx900`, `gfx906`, `gfx1030`, and `gfx1100` are strictly
//! `VerificationStatus::Unverified` specification profiles — NEVER claim untested GPUs as verified.

use crate::device::{GpuArchitecture, IsaTarget, VerificationStatus};
use crate::error::{DriverError, DriverResult};

/// CUDA architectural virtual warp width exposed to PTX/CUDA applications.
pub const CUDA_VIRTUAL_WARP_SIZE: u32 = 32;

/// Canonical LLVM AMDGPU target triple for HSA / compute code objects.
pub const AMDGPU_LLVM_TRIPLE: &str = "amdgcn-amd-amdhsa";

/// Physical hardware wavefront model vs. virtual CUDA warp model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WavefrontConfig {
    /// Default physical hardware wavefront width (`64` on GCN/Vega, `32` on RDNA2/RDNA3).
    pub physical_wavefront_size: u32,
    /// Virtual CUDA warp width (`32`) assumed by PTX warp shuffles/ballots/masks.
    pub virtual_cuda_warp_size: u32,
    /// Whether the hardware natively supports Wave32 execution mode.
    pub supports_wave32: bool,
    /// Whether the hardware natively supports Wave64 execution mode.
    pub supports_wave64: bool,
}

impl WavefrontConfig {
    /// Returns `true` if the default physical wavefront width differs from the 32-lane CUDA warp
    /// width (requiring wave64 half-masking / split-warp emulation in the PTX compiler).
    #[inline]
    pub const fn requires_warp32_emulation_in_default_mode(&self) -> bool {
        self.physical_wavefront_size != self.virtual_cuda_warp_size
    }

    /// Returns `true` if the architecture supports switching between Wave32 and Wave64 modes.
    #[inline]
    pub const fn is_dual_wave_mode(&self) -> bool {
        self.supports_wave32 && self.supports_wave64
    }

    /// Computes physical wavefronts required for `threads` in the default wavefront mode.
    #[inline]
    pub const fn physical_wavefronts_for_threads(&self, threads: u32) -> Option<u32> {
        if threads == 0 || self.physical_wavefront_size == 0 {
            return None;
        }
        Some(threads.div_ceil(self.physical_wavefront_size))
    }

    /// Computes virtual 32-lane CUDA warps required for `threads`.
    #[inline]
    pub const fn virtual_warps_for_threads(&self, threads: u32) -> Option<u32> {
        if threads == 0 || self.virtual_cuda_warp_size == 0 {
            return None;
        }
        Some(threads.div_ceil(self.virtual_cuda_warp_size))
    }
}

/// Hardware numeric data-type and dot/matrix instruction capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DtypeCapabilities {
    /// Scalar 16-bit FP16 storage & VOP1/2/3 instructions (`Feature16BitInsts`).
    pub fp16_storage: bool,
    /// Packed 2xFP16 (`v_pk_*_f16` / `FeatureVOP3PInsts`) native SIMD math.
    pub fp16_packed_math: bool,
    /// Native hardware BF16 math / matrix support (`v_wmma_*_bf16` / BF16 dot).
    pub bf16_hw: bool,
    /// IEEE 754 FP64 support (`FeatureFP64`).
    pub fp64: bool,
    /// Half-rate (1:2) FP64 throughput (`FeatureHalfRate64Ops`), vs quarter/1:16 consumer rate.
    pub fp64_half_rate: bool,
    /// Hardware 4x8-bit integer dot-product (`v_dot4_i32_i8` / `v_dot4_i32_iu8`, `FeatureDot2/7/8`).
    pub dp4a_hw: bool,
    /// Native Wave Matrix Multiply-Accumulate (`FeatureWMMA256bInsts` on RDNA3).
    pub wmma_hw: bool,
}

/// Hardware atomic operation capabilities (global/flat memory and LDS).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtomicCapabilities {
    /// Native 32-bit integer atomics in global/flat memory and LDS.
    pub i32_global_and_lds: bool,
    /// Native 64-bit integer atomics in global/flat memory and LDS.
    pub i64_global_and_lds: bool,
    /// Native hardware global/flat FP32 `atomicAdd` (`FeatureAtomicFadd*Insts`, `FeatureFlatAtomicFaddF32Inst`).
    pub f32_global_hw: bool,
    /// Native hardware LDS FP32 `ds_add_f32` / `ds_add_rtn_f32`.
    pub f32_lds_hw: bool,
    /// Native hardware global packed FP16 `atomicAdd` (`FeatureAtomicBufferGlobalPkAddF16Insts`).
    pub f16_packed_global_hw: bool,
}

/// Per-CU / per-workgroup LDS, register file, and thread-block limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkgroupLimits {
    /// Addressable Local Data Share per Compute Unit in bytes (`65_536` on GCN4/5 & RDNA2/3 CU).
    pub lds_bytes_per_cu: u32,
    /// Maximum LDS bytes allocatable by a single workgroup (`65_536`, `ac_gpu_info.c`).
    pub lds_bytes_per_workgroup: u32,
    /// Hardware LDS allocation granularity in bytes (`512` on GCN4/5, `1024` on RDNA2/3).
    pub lds_alloc_granularity_bytes: u32,
    /// Maximum threads per workgroup / CUDA block (`1024`).
    pub max_threads_per_workgroup: u32,
    /// Maximum `[x, y, z]` workgroup dimensions.
    pub max_workgroup_dim: [u32; 3],
    /// SIMD execution units per CU (`4` on GCN/Vega, `2` per CU / `4` per WGP on RDNA2/3).
    pub simds_per_cu: u32,
    /// Maximum resident waves per SIMD (`10` on GCN/Vega, `16` on RDNA2/3).
    pub max_waves_per_simd: u32,
    /// Physical Wave64-equivalent VGPRs per SIMD (`256` GCN/Vega, `512` RDNA2, `768` RDNA3).
    pub vgprs_per_simd_wave64: u32,
    /// Physical SGPRs per SIMD (`800` GCN/Vega, `1728` RDNA2/3).
    pub sgprs_per_simd: u32,
}

/// GPUVM address-space, page-table, sparse VMM, and RAS memory capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryCapabilities {
    /// GPU virtual address width in bits (`40` on GMC v8.1 Polaris, `48` on GMC v9/v10/v11).
    pub vm_address_bits: u8,
    /// Page-table walk depth (`2` on GMC v8.1, `4` on GMC v9/v10/v11).
    pub vm_page_table_levels: u8,
    /// Base GPUVM page size in bytes (`4096`).
    pub page_size_bytes: u32,
    /// Sparse / PRT virtual memory reservation & binding capability.
    pub sparse_vmm: bool,
    /// Page-fault replay (`FeatureXNACKOnOffModes`) hardware support.
    pub xnack: bool,
    /// SRAM ECC RAS mode (`FeatureSRAMECCOnOffModes`) hardware support.
    pub sram_ecc: bool,
}

/// Complete capability-driven AMD GPU architecture profile (`#![no_std]`, zero-heap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuArchProfile {
    pub isa: IsaTarget,
    pub architecture: GpuArchitecture,
    pub family_name: &'static str,
    pub representative_gpus: &'static str,
    pub llvm_target: &'static str,
    pub llvm_triple: &'static str,
    pub elf_mach_flag: u32,
    pub wavefront: WavefrontConfig,
    pub dtypes: DtypeCapabilities,
    pub atomics: AtomicCapabilities,
    pub workgroup: WorkgroupLimits,
    pub memory: MemoryCapabilities,
    /// Honest hardware verification state for Track A (Mesa RADV Vulkan compute path).
    pub track_a_status: VerificationStatus,
    /// Honest hardware verification state for Track B (Native Rust kernel driver `amdrive.ko`).
    pub track_b_native_status: VerificationStatus,
    /// Upstream source citation backing this profile's hardware facts.
    pub evidence_ref: &'static str,
}

impl GpuArchProfile {
    /// Returns `true` iff this GPU architecture has been verified on real hardware via Track A.
    #[inline]
    pub const fn is_track_a_hardware_verified(&self) -> bool {
        self.track_a_status.is_hardware_verified()
    }

    /// Returns `true` iff this GPU architecture has been verified on real hardware via Track B.
    #[inline]
    pub const fn is_track_b_hardware_verified(&self) -> bool {
        self.track_b_native_status.is_hardware_verified()
    }

    /// Maximum GPU virtual address space span in bytes (`1 << vm_address_bits`).
    #[inline]
    pub const fn vm_size_bytes(&self) -> u64 {
        if self.memory.vm_address_bits >= 64 {
            u64::MAX
        } else {
            1u64 << self.memory.vm_address_bits
        }
    }

    /// Validates a 3D workgroup / CUDA block dimension against this architecture's limits
    /// and returns total threads per workgroup on success.
    pub fn validate_workgroup_dims(&self, dim: [u32; 3]) -> DriverResult<u32> {
        if dim[0] == 0
            || dim[1] == 0
            || dim[2] == 0
            || dim[0] > self.workgroup.max_workgroup_dim[0]
            || dim[1] > self.workgroup.max_workgroup_dim[1]
            || dim[2] > self.workgroup.max_workgroup_dim[2]
        {
            return Err(DriverError::InvalidArgument);
        }
        let xy = dim[0]
            .checked_mul(dim[1])
            .ok_or(DriverError::InvalidArgument)?;
        let total = xy.checked_mul(dim[2]).ok_or(DriverError::InvalidArgument)?;
        if total == 0 || total > self.workgroup.max_threads_per_workgroup {
            return Err(DriverError::InvalidArgument);
        }
        Ok(total)
    }

    /// Validates a requested workgroup LDS allocation in bytes and returns the
    /// hardware-aligned allocation size (rounded up to `lds_alloc_granularity_bytes`).
    pub fn align_lds_allocation(&self, requested_bytes: u32) -> DriverResult<u32> {
        if requested_bytes == 0 {
            return Ok(0);
        }
        let gran = self.workgroup.lds_alloc_granularity_bytes;
        if gran == 0 {
            return Err(DriverError::InvalidArgument);
        }
        let aligned = requested_bytes
            .checked_add(gran - 1)
            .map(|v| (v / gran) * gran)
            .ok_or(DriverError::OutOfBounds)?;
        if aligned > self.workgroup.lds_bytes_per_workgroup {
            return Err(DriverError::OutOfMemory);
        }
        Ok(aligned)
    }
}

/// Verified profile for AMD Polaris 10/20 (`gfx803`, GCN 4.0, RX 590 GME).
pub const PROFILE_GFX803: GpuArchProfile = GpuArchProfile {
    isa: IsaTarget::Gfx803,
    architecture: GpuArchitecture::PolarisGcn4,
    family_name: "Polaris 10/20 (GCN 4.0 / VI)",
    representative_gpus: "Radeon RX 480/580/590/590 GME",
    llvm_target: "gfx803",
    llvm_triple: AMDGPU_LLVM_TRIPLE,
    elf_mach_flag: 0x2a,
    wavefront: WavefrontConfig {
        physical_wavefront_size: 64,
        virtual_cuda_warp_size: CUDA_VIRTUAL_WARP_SIZE,
        supports_wave32: false,
        supports_wave64: true,
    },
    dtypes: DtypeCapabilities {
        fp16_storage: true,
        fp16_packed_math: false,
        bf16_hw: false,
        fp64: true,
        fp64_half_rate: false,
        dp4a_hw: false,
        wmma_hw: false,
    },
    atomics: AtomicCapabilities {
        i32_global_and_lds: true,
        i64_global_and_lds: true,
        f32_global_hw: false,
        f32_lds_hw: true,
        f16_packed_global_hw: false,
    },
    workgroup: WorkgroupLimits {
        lds_bytes_per_cu: 65_536,
        lds_bytes_per_workgroup: 65_536,
        lds_alloc_granularity_bytes: 512,
        max_threads_per_workgroup: 1024,
        max_workgroup_dim: [1024, 1024, 1024],
        simds_per_cu: 4,
        max_waves_per_simd: 10,
        vgprs_per_simd_wave64: 256,
        sgprs_per_simd: 800,
    },
    memory: MemoryCapabilities {
        vm_address_bits: 40,
        vm_page_table_levels: 2,
        page_size_bytes: 4096,
        sparse_vmm: true,
        xnack: false,
        sram_ecc: false,
    },
    track_a_status: VerificationStatus::VulkanHardwareVerified,
    track_b_native_status: VerificationStatus::Blocked,
    evidence_ref: "llvm@2158560a (ELF.h:0x2a, GCNFeatures.td:FeatureVolcanicIslands), linux@693c2e04 (gmc_v8_0.c), mesa@111f037e (ac_gpu_info.c)",
};

/// Specification profile for AMD Vega 10 (`gfx900`, GCN 5.0) — UNVERIFIED on hardware.
pub const PROFILE_GFX900: GpuArchProfile = GpuArchProfile {
    isa: IsaTarget::Gfx900,
    architecture: GpuArchitecture::VegaGcn5,
    family_name: "Vega 10 (GCN 5.0)",
    representative_gpus: "Radeon RX Vega 56/64, Instinct MI25",
    llvm_target: "gfx900",
    llvm_triple: AMDGPU_LLVM_TRIPLE,
    elf_mach_flag: 0x2c,
    wavefront: WavefrontConfig {
        physical_wavefront_size: 64,
        virtual_cuda_warp_size: CUDA_VIRTUAL_WARP_SIZE,
        supports_wave32: false,
        supports_wave64: true,
    },
    dtypes: DtypeCapabilities {
        fp16_storage: true,
        fp16_packed_math: true,
        bf16_hw: false,
        fp64: true,
        fp64_half_rate: false,
        dp4a_hw: false,
        wmma_hw: false,
    },
    atomics: AtomicCapabilities {
        i32_global_and_lds: true,
        i64_global_and_lds: true,
        f32_global_hw: false,
        f32_lds_hw: true,
        f16_packed_global_hw: false,
    },
    workgroup: WorkgroupLimits {
        lds_bytes_per_cu: 65_536,
        lds_bytes_per_workgroup: 65_536,
        lds_alloc_granularity_bytes: 512,
        max_threads_per_workgroup: 1024,
        max_workgroup_dim: [1024, 1024, 1024],
        simds_per_cu: 4,
        max_waves_per_simd: 10,
        vgprs_per_simd_wave64: 256,
        sgprs_per_simd: 800,
    },
    memory: MemoryCapabilities {
        vm_address_bits: 48,
        vm_page_table_levels: 4,
        page_size_bytes: 4096,
        sparse_vmm: true,
        xnack: true,
        sram_ecc: false,
    },
    track_a_status: VerificationStatus::Unverified,
    track_b_native_status: VerificationStatus::Unverified,
    evidence_ref: "llvm@2158560a (ELF.h:0x2c, GCNFeatures.td:FeatureISAVersion9_0_0), linux@693c2e04 (gmc_v9_0.c), mesa@111f037e (ac_gpu_info.c)",
};

/// Specification profile for AMD Vega 20 (`gfx906`, GCN 5.1, MI50/MI60/Radeon VII) — UNVERIFIED on hardware.
pub const PROFILE_GFX906: GpuArchProfile = GpuArchProfile {
    isa: IsaTarget::Gfx906,
    architecture: GpuArchitecture::Vega20Gcn51,
    family_name: "Vega 20 (GCN 5.1)",
    representative_gpus: "Radeon Instinct MI50/MI60, Radeon VII",
    llvm_target: "gfx906",
    llvm_triple: AMDGPU_LLVM_TRIPLE,
    elf_mach_flag: 0x2f,
    wavefront: WavefrontConfig {
        physical_wavefront_size: 64,
        virtual_cuda_warp_size: CUDA_VIRTUAL_WARP_SIZE,
        supports_wave32: false,
        supports_wave64: true,
    },
    dtypes: DtypeCapabilities {
        fp16_storage: true,
        fp16_packed_math: true,
        bf16_hw: false,
        fp64: true,
        fp64_half_rate: true,
        dp4a_hw: true,
        wmma_hw: false,
    },
    atomics: AtomicCapabilities {
        i32_global_and_lds: true,
        i64_global_and_lds: true,
        f32_global_hw: false,
        f32_lds_hw: true,
        f16_packed_global_hw: false,
    },
    workgroup: WorkgroupLimits {
        lds_bytes_per_cu: 65_536,
        lds_bytes_per_workgroup: 65_536,
        lds_alloc_granularity_bytes: 512,
        max_threads_per_workgroup: 1024,
        max_workgroup_dim: [1024, 1024, 1024],
        simds_per_cu: 4,
        max_waves_per_simd: 10,
        vgprs_per_simd_wave64: 256,
        sgprs_per_simd: 800,
    },
    memory: MemoryCapabilities {
        vm_address_bits: 48,
        vm_page_table_levels: 4,
        page_size_bytes: 4096,
        sparse_vmm: true,
        xnack: true,
        sram_ecc: true,
    },
    track_a_status: VerificationStatus::Unverified,
    track_b_native_status: VerificationStatus::Unverified,
    evidence_ref: "llvm@2158560a (ELF.h:0x2f, GCNFeatures.td:FeatureISAVersion9_0_6/FeatureDot2Insts/FeatureHalfRate64Ops), linux@693c2e04 (gmc_v9_0.c), mesa@111f037e (ac_gpu_info.c)",
};

/// Specification profile for AMD RDNA 2 (`gfx1030`, Sienna Cichlid) — UNVERIFIED on hardware.
pub const PROFILE_GFX1030: GpuArchProfile = GpuArchProfile {
    isa: IsaTarget::Gfx1030,
    architecture: GpuArchitecture::Rdna2,
    family_name: "RDNA 2 (GFX10.3 / Navi 21)",
    representative_gpus: "Radeon RX 6800/6800 XT/6900 XT/6950 XT",
    llvm_target: "gfx1030",
    llvm_triple: AMDGPU_LLVM_TRIPLE,
    elf_mach_flag: 0x36,
    wavefront: WavefrontConfig {
        physical_wavefront_size: 32,
        virtual_cuda_warp_size: CUDA_VIRTUAL_WARP_SIZE,
        supports_wave32: true,
        supports_wave64: true,
    },
    dtypes: DtypeCapabilities {
        fp16_storage: true,
        fp16_packed_math: true,
        bf16_hw: false,
        fp64: true,
        fp64_half_rate: false,
        dp4a_hw: true,
        wmma_hw: false,
    },
    atomics: AtomicCapabilities {
        i32_global_and_lds: true,
        i64_global_and_lds: true,
        f32_global_hw: false,
        f32_lds_hw: true,
        f16_packed_global_hw: false,
    },
    workgroup: WorkgroupLimits {
        lds_bytes_per_cu: 65_536,
        lds_bytes_per_workgroup: 65_536,
        lds_alloc_granularity_bytes: 1024,
        max_threads_per_workgroup: 1024,
        max_workgroup_dim: [1024, 1024, 1024],
        simds_per_cu: 2,
        max_waves_per_simd: 16,
        vgprs_per_simd_wave64: 512,
        sgprs_per_simd: 1728,
    },
    memory: MemoryCapabilities {
        vm_address_bits: 48,
        vm_page_table_levels: 4,
        page_size_bytes: 4096,
        sparse_vmm: true,
        xnack: false,
        sram_ecc: false,
    },
    track_a_status: VerificationStatus::Unverified,
    track_b_native_status: VerificationStatus::Unverified,
    evidence_ref: "llvm@2158560a (ELF.h:0x36, GCNFeatures.td:FeatureISAVersion10_3_0/FeatureSupportsWave32/FeatureDot2Insts), linux@693c2e04 (gmc_v10_0.c), mesa@111f037e (ac_gpu_info.c)",
};

/// Specification profile for AMD RDNA 3 (`gfx1100`, Plum Bonito) — UNVERIFIED on hardware.
pub const PROFILE_GFX1100: GpuArchProfile = GpuArchProfile {
    isa: IsaTarget::Gfx1100,
    architecture: GpuArchitecture::Rdna3,
    family_name: "RDNA 3 (GFX11.0 / Navi 31)",
    representative_gpus: "Radeon RX 7900 XT/7900 XTX, PRO W7900",
    llvm_target: "gfx1100",
    llvm_triple: AMDGPU_LLVM_TRIPLE,
    elf_mach_flag: 0x41,
    wavefront: WavefrontConfig {
        physical_wavefront_size: 32,
        virtual_cuda_warp_size: CUDA_VIRTUAL_WARP_SIZE,
        supports_wave32: true,
        supports_wave64: true,
    },
    dtypes: DtypeCapabilities {
        fp16_storage: true,
        fp16_packed_math: true,
        bf16_hw: true,
        fp64: true,
        fp64_half_rate: false,
        dp4a_hw: true,
        wmma_hw: true,
    },
    atomics: AtomicCapabilities {
        i32_global_and_lds: true,
        i64_global_and_lds: true,
        f32_global_hw: true,
        f32_lds_hw: true,
        f16_packed_global_hw: false,
    },
    workgroup: WorkgroupLimits {
        lds_bytes_per_cu: 65_536,
        lds_bytes_per_workgroup: 65_536,
        lds_alloc_granularity_bytes: 1024,
        max_threads_per_workgroup: 1024,
        max_workgroup_dim: [1024, 1024, 1024],
        simds_per_cu: 2,
        max_waves_per_simd: 16,
        vgprs_per_simd_wave64: 768,
        sgprs_per_simd: 1728,
    },
    memory: MemoryCapabilities {
        vm_address_bits: 48,
        vm_page_table_levels: 4,
        page_size_bytes: 4096,
        sparse_vmm: true,
        xnack: false,
        sram_ecc: false,
    },
    track_a_status: VerificationStatus::Unverified,
    track_b_native_status: VerificationStatus::Unverified,
    evidence_ref: "llvm@2158560a (ELF.h:0x41, GCNFeatures.td:FeatureISAVersion11_0_0/FeatureWMMA256bInsts/FeatureAtomicFaddRtnInsts), linux@693c2e04 (gmc_v11_0.c), mesa@111f037e (ac_gpu_info.c)",
};

const ALL_PROFILES: [GpuArchProfile; 5] = [
    PROFILE_GFX803,
    PROFILE_GFX900,
    PROFILE_GFX906,
    PROFILE_GFX1030,
    PROFILE_GFX1100,
];

/// Static `#![no_std]` registry of capability-driven AMD GPU architecture profiles.
#[derive(Clone, Copy, Debug)]
pub struct GpuArchRegistry;

impl GpuArchRegistry {
    /// Returns all registered AMD GPU architecture profiles in chronological ISA order.
    #[inline]
    pub const fn all() -> &'static [GpuArchProfile] {
        &ALL_PROFILES
    }

    /// Looks up the static architecture profile for a given [`IsaTarget`].
    #[inline]
    pub const fn lookup(isa: IsaTarget) -> &'static GpuArchProfile {
        match isa {
            IsaTarget::Gfx803 => &PROFILE_GFX803,
            IsaTarget::Gfx900 => &PROFILE_GFX900,
            IsaTarget::Gfx906 => &PROFILE_GFX906,
            IsaTarget::Gfx1030 => &PROFILE_GFX1030,
            IsaTarget::Gfx1100 => &PROFILE_GFX1100,
        }
    }

    /// Looks up an architecture profile by LLVM AMDGPU target string (e.g. `"gfx803"`).
    pub fn lookup_by_llvm_target(target: &str) -> Option<&'static GpuArchProfile> {
        IsaTarget::from_llvm_target(target).map(Self::lookup)
    }

    /// Looks up an architecture profile by LLVM ELF `e_flags` machine code (e.g. `0x2a`).
    pub fn lookup_by_elf_mach(elf_mach: u32) -> Option<&'static GpuArchProfile> {
        let mut i = 0;
        while i < ALL_PROFILES.len() {
            if ALL_PROFILES[i].elf_mach_flag == elf_mach {
                return Some(&ALL_PROFILES[i]);
            }
            i += 1;
        }
        None
    }

    /// Counts how many profiles are hardware-verified on Track A (Vulkan/RADV).
    pub const fn track_a_verified_count() -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < ALL_PROFILES.len() {
            if ALL_PROFILES[i].is_track_a_hardware_verified() {
                count += 1;
            }
            i += 1;
        }
        count
    }

    /// Counts how many profiles are hardware-verified on Track B (Native kernel driver).
    pub const fn track_b_verified_count() -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < ALL_PROFILES.len() {
            if ALL_PROFILES[i].is_track_b_hardware_verified() {
                count += 1;
            }
            i += 1;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_contains_all_five_amd_targets_with_consistent_metadata() {
        let all = GpuArchRegistry::all();
        assert_eq!(all.len(), 5);

        for profile in all {
            assert_eq!(profile.llvm_target, profile.isa.as_str());
            assert_eq!(profile.elf_mach_flag, profile.isa.elf_mach_flag());
            assert_eq!(profile.architecture, profile.isa.architecture());
            assert_eq!(
                profile.wavefront.physical_wavefront_size,
                profile.isa.wavefront_size()
            );
            assert_eq!(
                profile.wavefront.virtual_cuda_warp_size,
                CUDA_VIRTUAL_WARP_SIZE
            );
            assert_eq!(profile.llvm_triple, AMDGPU_LLVM_TRIPLE);
            assert_eq!(
                GpuArchRegistry::lookup_by_llvm_target(profile.llvm_target),
                Some(profile)
            );
            assert_eq!(
                GpuArchRegistry::lookup_by_elf_mach(profile.elf_mach_flag),
                Some(profile)
            );
        }
        assert_eq!(GpuArchRegistry::lookup_by_llvm_target("gfx999"), None);
        assert_eq!(GpuArchRegistry::lookup_by_elf_mach(0xFF), None);
    }

    #[test]
    fn honest_verification_status_only_marks_gfx803_track_a_verified() {
        assert_eq!(GpuArchRegistry::track_a_verified_count(), 1);
        assert_eq!(GpuArchRegistry::track_b_verified_count(), 0);

        let gfx803 = GpuArchRegistry::lookup(IsaTarget::Gfx803);
        assert_eq!(
            gfx803.track_a_status,
            VerificationStatus::VulkanHardwareVerified
        );
        assert_eq!(gfx803.track_b_native_status, VerificationStatus::Blocked);
        assert!(gfx803.is_track_a_hardware_verified());
        assert!(!gfx803.is_track_b_hardware_verified());

        for untested in [
            IsaTarget::Gfx900,
            IsaTarget::Gfx906,
            IsaTarget::Gfx1030,
            IsaTarget::Gfx1100,
        ] {
            let p = GpuArchRegistry::lookup(untested);
            assert_eq!(p.track_a_status, VerificationStatus::Unverified);
            assert_eq!(p.track_b_native_status, VerificationStatus::Unverified);
            assert!(!p.is_track_a_hardware_verified());
            assert!(!p.is_track_b_hardware_verified());
        }
    }

    #[test]
    fn wavefront_and_dtype_capabilities_match_verified_isa_specs() {
        let p803 = GpuArchRegistry::lookup(IsaTarget::Gfx803);
        assert_eq!(p803.wavefront.physical_wavefront_size, 64);
        assert!(p803.wavefront.requires_warp32_emulation_in_default_mode());
        assert!(!p803.wavefront.is_dual_wave_mode());
        assert!(!p803.dtypes.dp4a_hw);
        assert!(!p803.dtypes.fp16_packed_math);
        assert_eq!(p803.memory.vm_address_bits, 40);
        assert_eq!(p803.vm_size_bytes(), 1u64 << 40);

        let p900 = GpuArchRegistry::lookup(IsaTarget::Gfx900);
        assert!(p900.dtypes.fp16_packed_math);
        assert!(!p900.dtypes.dp4a_hw);
        assert!(!p900.dtypes.fp64_half_rate);
        assert_eq!(p900.memory.vm_address_bits, 48);

        let p906 = GpuArchRegistry::lookup(IsaTarget::Gfx906);
        assert!(p906.dtypes.dp4a_hw);
        assert!(p906.dtypes.fp64_half_rate);
        assert!(p906.memory.sram_ecc);
        assert!(!p906.atomics.f32_global_hw);

        let p1030 = GpuArchRegistry::lookup(IsaTarget::Gfx1030);
        assert_eq!(p1030.wavefront.physical_wavefront_size, 32);
        assert!(p1030.wavefront.is_dual_wave_mode());
        assert!(!p1030.wavefront.requires_warp32_emulation_in_default_mode());
        assert!(p1030.dtypes.dp4a_hw);
        assert!(!p1030.dtypes.bf16_hw);
        assert!(!p1030.dtypes.wmma_hw);
        assert_eq!(
            p1030.wavefront.physical_wavefronts_for_threads(128),
            Some(4)
        );
        assert_eq!(p803.wavefront.physical_wavefronts_for_threads(128), Some(2));
        assert_eq!(p803.wavefront.virtual_warps_for_threads(128), Some(4));

        let p1100 = GpuArchRegistry::lookup(IsaTarget::Gfx1100);
        assert_eq!(p1100.wavefront.physical_wavefront_size, 32);
        assert!(p1100.wavefront.is_dual_wave_mode());
        assert!(p1100.dtypes.bf16_hw);
        assert!(p1100.dtypes.dp4a_hw);
        assert!(p1100.dtypes.wmma_hw);
        assert!(p1100.atomics.f32_global_hw);
        assert_eq!(p1100.workgroup.vgprs_per_simd_wave64, 768);
    }

    #[test]
    fn workgroup_and_lds_validation_respects_granularity_and_limits() {
        let p803 = GpuArchRegistry::lookup(IsaTarget::Gfx803);
        let p1030 = GpuArchRegistry::lookup(IsaTarget::Gfx1030);

        assert_eq!(p803.validate_workgroup_dims([256, 1, 1]), Ok(256));
        assert_eq!(p803.validate_workgroup_dims([16, 16, 4]), Ok(1024));
        assert_eq!(
            p803.validate_workgroup_dims([1025, 1, 1]),
            Err(DriverError::InvalidArgument)
        );
        assert_eq!(
            p803.validate_workgroup_dims([32, 32, 2]),
            Err(DriverError::InvalidArgument)
        );
        assert_eq!(
            p803.validate_workgroup_dims([0, 1, 1]),
            Err(DriverError::InvalidArgument)
        );

        assert_eq!(p803.align_lds_allocation(0), Ok(0));
        assert_eq!(p803.align_lds_allocation(1), Ok(512));
        assert_eq!(p1030.align_lds_allocation(1), Ok(1024));
        assert_eq!(p803.align_lds_allocation(65_536), Ok(65_536));
        assert_eq!(
            p803.align_lds_allocation(65_537),
            Err(DriverError::OutOfMemory)
        );
    }
}
