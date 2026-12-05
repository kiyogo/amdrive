//! Polaris 10 (`gfx803`) Device Lifecycle, Bring-up State Machine & Unified Controller (`#![no_std]`).
//!
//! Implements the full Polaris 10 driver bring-up, rollback-on-failure, cross-ring dispatch,
//! VM-fault / `VRAM_LOST` recovery, suspend/resume, and deterministic teardown FSM matching:
//! - `torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790`:
//!   - `drivers/gpu/drm/amd/amdgpu/vi.c`: `vi_set_ip_blocks()` `CHIP_POLARIS10` ordering
//!     (`vi_common` -> `gmc_v8_1` -> `tonga_ih` -> `gfx_v8_0` -> `sdma_v3_1` -> `pp_smu`)
//!   - `drivers/gpu/drm/amd/amdgpu/amdgpu_device.c`: `amdgpu_device_ip_init()`,
//!     `amdgpu_device_ip_fini_early()`, `amdgpu_device_ip_fini()`, `amdgpu_device_gpu_recover()`
//!   - `drivers/gpu/drm/amd/amdgpu/tonga_ih.c`: `tonga_ih_enable_interrupts()`,
//!     `tonga_ih_disable_interrupts()`
//!   - `drivers/gpu/drm/amd/amdgpu/gfx_v8_0.c`: `gfx_v8_0_cp_compute_enable()`
//!   - `drivers/gpu/drm/amd/amdgpu/sdma_v3_0.c`: SDMA v3.0/v3.1 RB/IB/Doorbell init & halt

use amdrive_core::{BufferHandle, DeviceCapabilities, DriverError, DriverResult, GpuVa, PhysAddr};

use crate::PolarisHal;
use crate::bo::{BoPlacement, BoTable, BoTeardownSummary};
use crate::fence::{FenceRecord, FenceTimeline};
use crate::gpuvm::{Gmc8GpuVm, TlbFlushReceipt};
use crate::ih::{IhRingCursor, PolarisIvEntry};
use crate::mmio::{
    BIF_FB_EN_READ_MASK, BIF_FB_EN_WRITE_MASK, CP_MEC_CNTL_MEC_ME1_HALT_MASK,
    CP_MEC_CNTL_MEC_ME2_HALT_MASK, Gmc8VmFaultInfo, IH_RB_CNTL_ENABLE_INTR_MASK,
    IH_RB_CNTL_RB_ENABLE_MASK, MM_BIF_FB_EN, MM_CP_MEC_CNTL, MM_IH_RB_BASE, MM_IH_RB_CNTL,
    MM_IH_RB_RPTR, MM_IH_RB_WPTR, MM_SDMA0_F32_CNTL, MM_SDMA0_GFX_DOORBELL, MM_SDMA0_GFX_IB_CNTL,
    MM_SDMA0_GFX_RB_BASE, MM_SDMA0_GFX_RB_BASE_HI, MM_SDMA0_GFX_RB_CNTL, MM_SDMA0_GFX_RB_RPTR,
    MM_SDMA0_GFX_RB_WPTR, MM_VM_CONTEXT1_CNTL, MmioBus, SDMA_F32_CNTL_HALT_MASK,
    SDMA_GFX_DOORBELL_ENABLE_MASK, SDMA_GFX_IB_CNTL_IB_ENABLE_MASK,
    SDMA_GFX_RB_CNTL_RB_ENABLE_MASK, SDMA_GFX_RB_CNTL_RB_VMID_SHIFT,
    VM_CONTEXT1_CNTL_ENABLE_CONTEXT_MASK, VM_CONTEXT1_CNTL_PAGE_TABLE_BLOCK_SIZE_SHIFT,
    VM_CONTEXT1_CNTL_PAGE_TABLE_DEPTH_SHIFT, program_vmid_page_table_base,
    read_and_clear_gmc8_vm_fault,
};
use crate::pci::{PolarisVariant, classify_polaris10};
use crate::pm4::ComputeDispatchDesc;
use crate::pm4_validator::validate_polaris_compute_ib;
use crate::recovery::{RecoveryController, RecoveryEvent, RecoveryState};
use crate::ring::{DoorbellCommit, PolarisRing, PolarisRingKind};
use crate::scheduler::{ContextPriority, QueueScheduler, ScheduledJob};
use crate::sdma::{submit_sdma_indirect_job, validate_sdma_v3_ib};
use crate::sync::{IhCompletionSummary, SyncObjHandle, SyncTimelineTable, TimelinePoint};
use crate::ucode::{parse_gfx_v1_0, parse_rlc_v2_0, parse_sdma_v1};
use crate::vm::PteFlags;

/// Exact Polaris 10 (`gfx803`) driver bring-up & teardown lifecycle phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DeviceLifecycleState {
    /// Device unprobed or cleanly torn down prior to probe.
    Unprobed = 0,
    /// PCI ID (`1002:67DF`, `1002:6FDF`, or revision-gated `1002:67FF`) & capabilities verified.
    PciValidated = 1,
    /// BAR5 MMIO bus validated and BIF frame-buffer read/write aperture confirmed.
    MmioMapped = 2,
    /// Required Polaris 10 microcode headers + IEEE CRC-32 verified (`MEC`, `SDMA`, `RLC`).
    UcodeValidated = 3,
    /// GMC v8.1 2-level 40-bit GPUVM root page directory and VMID context programmed + flushed.
    GmcV8Ready = 4,
    /// Tonga/VI Interrupt Handler (IH v3.0) ring base programmed and interrupts enabled.
    IhV3Ready = 5,
    /// SDMA v3.1 engine ring/IB/doorbell unhalted and ready.
    SdmaV3Ready = 6,
    /// GFX v8.0 / MEC compute micro-engines unhalted (`mmCP_MEC_CNTL = 0`) and ring ready.
    GfxMecReady = 7,
    /// All IP blocks initialized; device accepting jobs, BO allocations, and timeline syncs.
    Operational = 8,
    /// Device suspended (engines drained & halted, state retained for resume).
    Suspending = 9,
    /// Device undergoing GPU reset / `VRAM_LOST` recovery.
    Resetting = 10,
    /// Device cleanly shut down (`hw_fini` + `sw_fini` completed in reverse IP order).
    Stopped = 11,
}

/// Polaris 10 microcode images validated during [`DeviceLifecycleState::UcodeValidated`].
#[derive(Clone, Copy, Debug)]
pub struct PolarisUcodeSet<'a> {
    pub mec_fw: &'a [u8],
    pub sdma_fw: &'a [u8],
    pub rlc_fw: &'a [u8],
}

/// Hardware configuration parameters required to bring up a [`PolarisDeviceController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolarisDeviceConfig {
    pub vmid: u8,
    pub pd_phys_base: PhysAddr,
    pub pt_pool_phys_base: PhysAddr,
    pub ih_ring_gpu_addr: PhysAddr,
    pub sdma_ring_gpu_addr: PhysAddr,
    pub fence_writeback_va: GpuVa,
    pub max_consecutive_resets: u32,
}

/// Fault stage selector for deterministic bring-up failure & rollback testing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BringupFaultInjection {
    None,
    FailAtMmio,
    FailAtUcode,
    FailAtGmc,
    FailAtIh,
    FailAtSdma,
    FailAtGfxMec,
}

/// Diagnostic snapshot of IP-block enablement flags to verify zero leaked state on rollback/stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IpBlockStatus {
    pub pci_ok: bool,
    pub mmio_ok: bool,
    pub ucode_ok: bool,
    pub gmc_hw: bool,
    pub ih_hw: bool,
    pub sdma_hw: bool,
    pub gfx_mec_hw: bool,
}

impl IpBlockStatus {
    pub const EMPTY: Self = Self {
        pci_ok: false,
        mmio_ok: false,
        ucode_ok: false,
        gmc_hw: false,
        ih_hw: false,
        sdma_hw: false,
        gfx_mec_hw: false,
    };
}

/// Receipt returned after consuming a single IH v3.0 Interrupt Vector entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IhPollOutcome {
    pub iv: PolarisIvEntry,
    pub completion: Option<IhCompletionSummary>,
    pub vm_fault: Option<Gmc8VmFaultInfo>,
}

/// Receipt returned after dispatching an SDMA or Compute job to hardware rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchReceipt {
    pub job_id: u64,
    pub context_id: u32,
    pub ring: PolarisRingKind,
    pub fence: FenceRecord,
    pub doorbell: DoorbellCommit,
}

/// Unified `#![no_std]` Polaris 10 (`gfx803`) Device Controller integrating lifecycle FSM,
/// `PolarisHal`, `Gmc8GpuVm`, `BoTable`, `SyncTimelineTable`, `IhRingCursor`, `PolarisRing`
/// (SDMA0 + MEC0), `FenceTimeline`, `QueueScheduler`, and `RecoveryController`.
#[derive(Debug)]
pub struct PolarisDeviceController<
    const RING_CAP: usize = 128,
    const IH_BYTES: usize = 128,
    const MAX_PT_BLOCKS: usize = 8,
    const MAX_BOS: usize = 32,
    const MAX_SYNCS: usize = 16,
    const MAX_CTX: usize = 8,
    const MAX_JOBS: usize = 32,
> {
    state: DeviceLifecycleState,
    ip_status: IpBlockStatus,
    hal: Option<PolarisHal>,
    variant: Option<PolarisVariant>,
    config: Option<PolarisDeviceConfig>,
    gpuvm: Gmc8GpuVm<MAX_PT_BLOCKS>,
    gpuvm_active: bool,
    ih_cursor: Option<IhRingCursor>,
    sdma_ring: Option<PolarisRing<RING_CAP>>,
    mec_ring: Option<PolarisRing<RING_CAP>>,
    sdma_fences: FenceTimeline<16>,
    mec_fences: FenceTimeline<16>,
    scheduler: QueueScheduler<MAX_CTX, MAX_JOBS>,
    bo_table: BoTable<MAX_BOS>,
    sync_table: SyncTimelineTable<MAX_SYNCS, 32>,
    recovery: RecoveryController,
    mec_fw_version: u32,
    sdma_fw_version: u32,
    rlc_fw_version: u32,
    sdma_trap_ctx_counter: u32,
}

impl<
    const RING_CAP: usize,
    const IH_BYTES: usize,
    const MAX_PT_BLOCKS: usize,
    const MAX_BOS: usize,
    const MAX_SYNCS: usize,
    const MAX_CTX: usize,
    const MAX_JOBS: usize,
>
    PolarisDeviceController<
        RING_CAP,
        IH_BYTES,
        MAX_PT_BLOCKS,
        MAX_BOS,
        MAX_SYNCS,
        MAX_CTX,
        MAX_JOBS,
    >
{
    /// Creates an unprobed Polaris 10 device controller.
    pub const fn new() -> Self {
        Self {
            state: DeviceLifecycleState::Unprobed,
            ip_status: IpBlockStatus::EMPTY,
            hal: None,
            variant: None,
            config: None,
            gpuvm: Gmc8GpuVm::placeholder(),
            gpuvm_active: false,
            ih_cursor: None,
            sdma_ring: None,
            mec_ring: None,
            sdma_fences: FenceTimeline::new(0),
            mec_fences: FenceTimeline::new(0),
            scheduler: QueueScheduler::new(),
            bo_table: BoTable::new(),
            sync_table: SyncTimelineTable::new(),
            recovery: RecoveryController::new(3),
            mec_fw_version: 0,
            sdma_fw_version: 0,
            rlc_fw_version: 0,
            sdma_trap_ctx_counter: 0,
        }
    }

    pub const fn state(&self) -> DeviceLifecycleState {
        self.state
    }

    pub const fn ip_status(&self) -> IpBlockStatus {
        self.ip_status
    }

    pub const fn hal(&self) -> Option<&PolarisHal> {
        self.hal.as_ref()
    }

    pub const fn variant(&self) -> Option<PolarisVariant> {
        self.variant
    }

    pub const fn recovery(&self) -> &RecoveryController {
        &self.recovery
    }

    pub const fn bo_table(&self) -> &BoTable<MAX_BOS> {
        &self.bo_table
    }

    pub const fn sync_table(&self) -> &SyncTimelineTable<MAX_SYNCS, 32> {
        &self.sync_table
    }

    pub const fn gpuvm(&self) -> Option<&Gmc8GpuVm<MAX_PT_BLOCKS>> {
        if self.gpuvm_active {
            Some(&self.gpuvm)
        } else {
            None
        }
    }

    pub const fn sdma_ring(&self) -> Option<&PolarisRing<RING_CAP>> {
        self.sdma_ring.as_ref()
    }

    pub const fn mec_ring(&self) -> Option<&PolarisRing<RING_CAP>> {
        self.mec_ring.as_ref()
    }

    pub const fn sdma_fences(&self) -> &FenceTimeline<16> {
        &self.sdma_fences
    }

    pub const fn mec_fences(&self) -> &FenceTimeline<16> {
        &self.mec_fences
    }

    pub const fn scheduler(&self) -> &QueueScheduler<MAX_CTX, MAX_JOBS> {
        &self.scheduler
    }

    /// Executes the full Polaris 10 bring-up pipeline with deterministic reverse-order rollback
    /// if any IP initialization stage fails (`amdgpu_device_ip_init` semantics).
    pub fn bring_up(
        &mut self,
        caps: DeviceCapabilities,
        config: PolarisDeviceConfig,
        ucode: PolarisUcodeSet<'_>,
        bus: &mut impl MmioBus,
        fault_inject: BringupFaultInjection,
    ) -> DriverResult<()> {
        if !matches!(
            self.state,
            DeviceLifecycleState::Unprobed | DeviceLifecycleState::Stopped
        ) {
            return Err(DriverError::InvalidArgument);
        }
        if config.vmid >= 16 || config.vmid == 0 {
            return Err(DriverError::InvalidArgument);
        }

        let res = self.bring_up_inner(caps, config, ucode, bus, fault_inject);
        if res.is_err() {
            self.rollback_partial_init(bus);
        }
        res
    }

    fn bring_up_inner(
        &mut self,
        caps: DeviceCapabilities,
        config: PolarisDeviceConfig,
        ucode: PolarisUcodeSet<'_>,
        bus: &mut impl MmioBus,
        fault_inject: BringupFaultInjection,
    ) -> DriverResult<()> {
        // Stage 1: PciValidated (`amdgpu_drv.c` PCI IDs + `PolarisHal` capabilities)
        let variant = classify_polaris10(caps.pci).ok_or(DriverError::UnsupportedDevice)?;
        let hal = PolarisHal::new(caps)?;
        self.variant = Some(variant);
        self.hal = Some(hal);
        self.config = Some(config);
        self.recovery = RecoveryController::new(config.max_consecutive_resets);
        self.ip_status.pci_ok = true;
        self.state = DeviceLifecycleState::PciValidated;

        // Stage 2: MmioMapped (`vi_common_ip_block`: verify BAR5 BIF framebuffer aperture)
        if fault_inject == BringupFaultInjection::FailAtMmio {
            return Err(DriverError::IoFailure);
        }
        let fb_en = bus.read32(MM_BIF_FB_EN)?;
        if (fb_en & (BIF_FB_EN_READ_MASK | BIF_FB_EN_WRITE_MASK))
            != (BIF_FB_EN_READ_MASK | BIF_FB_EN_WRITE_MASK)
        {
            return Err(DriverError::IoFailure);
        }
        self.ip_status.mmio_ok = true;
        self.state = DeviceLifecycleState::MmioMapped;

        // Stage 3: UcodeValidated (`amdgpu_ucode_validate` CRC-32 + header check)
        if fault_inject == BringupFaultInjection::FailAtUcode {
            return Err(DriverError::IoFailure);
        }
        let mec_hdr = parse_gfx_v1_0(ucode.mec_fw)?;
        let sdma_hdr = parse_sdma_v1(ucode.sdma_fw)?;
        let rlc_hdr = parse_rlc_v2_0(ucode.rlc_fw)?;
        self.mec_fw_version = mec_hdr.common.ucode_version;
        self.sdma_fw_version = sdma_hdr.common.ucode_version;
        self.rlc_fw_version = rlc_hdr.common.ucode_version;
        self.ip_status.ucode_ok = true;
        self.state = DeviceLifecycleState::UcodeValidated;

        // Stage 4: GmcV8Ready (`gmc_v8_1_ip_block`: 2-level 40-bit GPUVM + VMID context + TLB flush)
        if fault_inject == BringupFaultInjection::FailAtGmc {
            return Err(DriverError::IoFailure);
        }
        self.gpuvm
            .reinit(config.vmid, config.pd_phys_base, config.pt_pool_phys_base)?;
        self.program_gmc_v8_hw(bus, config.vmid, config.pd_phys_base)?;
        // Force an initial TLB invalidation on bring-up by using `trigger_vm_tlb_invalidate`.
        let _ = crate::mmio::trigger_vm_tlb_invalidate(bus, 1u16 << config.vmid)?;
        let _ = self.gpuvm.flush_tlb(bus)?;
        self.gpuvm_active = true;
        self.ip_status.gmc_hw = true;
        self.state = DeviceLifecycleState::GmcV8Ready;

        // Stage 5: IhV3Ready (`tonga_ih_ip_block`: IH v3.0 ring cursor & interrupts enabled)
        if fault_inject == BringupFaultInjection::FailAtIh {
            return Err(DriverError::IoFailure);
        }
        let ih_cursor = IhRingCursor::new(IH_BYTES as u32)?;
        self.enable_ih_v3_hw(bus, config.ih_ring_gpu_addr)?;
        self.ih_cursor = Some(ih_cursor);
        self.ip_status.ih_hw = true;
        self.state = DeviceLifecycleState::IhV3Ready;

        // Stage 6: SdmaV3Ready (`sdma_v3_1_ip_block`: SDMA0 ring, IB enable, doorbell, unhalt)
        if fault_inject == BringupFaultInjection::FailAtSdma {
            return Err(DriverError::IoFailure);
        }
        let sdma_ring = PolarisRing::<RING_CAP>::new(PolarisRingKind::Sdma(0))?;
        self.enable_sdma_v3_hw(bus, config.vmid, config.sdma_ring_gpu_addr)?;
        self.sdma_ring = Some(sdma_ring);
        self.ip_status.sdma_hw = true;
        self.state = DeviceLifecycleState::SdmaV3Ready;

        // Stage 7: GfxMecReady (`gfx_v8_0_ip_block`: unhalt MEC ME1/ME2 -> Operational)
        if fault_inject == BringupFaultInjection::FailAtGfxMec {
            return Err(DriverError::IoFailure);
        }
        let mec_ring = PolarisRing::<RING_CAP>::new(PolarisRingKind::ComputeMec(0))?;
        bus.write32(MM_CP_MEC_CNTL, 0)?;
        self.mec_ring = Some(mec_ring);
        self.ip_status.gfx_mec_hw = true;
        self.state = DeviceLifecycleState::GfxMecReady;

        // Stage 8: Operational
        self.state = DeviceLifecycleState::Operational;
        Ok(())
    }

    fn program_gmc_v8_hw(
        &self,
        bus: &mut impl MmioBus,
        vmid: u8,
        pd_phys_base: PhysAddr,
    ) -> DriverResult<()> {
        program_vmid_page_table_base(bus, vmid, pd_phys_base)?;
        let cntl = VM_CONTEXT1_CNTL_ENABLE_CONTEXT_MASK
            | (1u32 << VM_CONTEXT1_CNTL_PAGE_TABLE_DEPTH_SHIFT)
            | (9u32 << VM_CONTEXT1_CNTL_PAGE_TABLE_BLOCK_SIZE_SHIFT);
        bus.write32(MM_VM_CONTEXT1_CNTL, cntl)
    }

    fn enable_ih_v3_hw(
        &self,
        bus: &mut impl MmioBus,
        ih_ring_gpu_addr: PhysAddr,
    ) -> DriverResult<()> {
        let rb_size_log2 = (IH_BYTES as u32 / 4).trailing_zeros();
        bus.write32(MM_IH_RB_BASE, (ih_ring_gpu_addr.raw() >> 8) as u32)?;
        bus.write32(MM_IH_RB_RPTR, 0)?;
        bus.write32(MM_IH_RB_WPTR, 0)?;
        let cntl =
            IH_RB_CNTL_RB_ENABLE_MASK | IH_RB_CNTL_ENABLE_INTR_MASK | ((rb_size_log2 & 0x1F) << 1);
        bus.write32(MM_IH_RB_CNTL, cntl)
    }

    fn disable_ih_v3_hw(&self, bus: &mut impl MmioBus) {
        let _ = bus.write32(MM_IH_RB_CNTL, 0);
        let _ = bus.write32(MM_IH_RB_RPTR, 0);
        let _ = bus.write32(MM_IH_RB_WPTR, 0);
    }

    fn enable_sdma_v3_hw(
        &self,
        bus: &mut impl MmioBus,
        vmid: u8,
        sdma_ring_gpu_addr: PhysAddr,
    ) -> DriverResult<()> {
        bus.write32(MM_SDMA0_F32_CNTL, SDMA_F32_CNTL_HALT_MASK)?;
        bus.write32(MM_SDMA0_GFX_RB_CNTL, 0)?;
        bus.write32(MM_SDMA0_GFX_RB_BASE, (sdma_ring_gpu_addr.raw() >> 8) as u32)?;
        bus.write32(
            MM_SDMA0_GFX_RB_BASE_HI,
            (sdma_ring_gpu_addr.raw() >> 40) as u32,
        )?;
        bus.write32(MM_SDMA0_GFX_RB_RPTR, 0)?;
        bus.write32(MM_SDMA0_GFX_RB_WPTR, 0)?;
        bus.write32(MM_SDMA0_GFX_IB_CNTL, SDMA_GFX_IB_CNTL_IB_ENABLE_MASK)?;
        bus.write32(
            MM_SDMA0_GFX_DOORBELL,
            SDMA_GFX_DOORBELL_ENABLE_MASK | crate::ring::AMDGPU_DOORBELL_SDMA_ENGINE0,
        )?;
        let rb_cntl = SDMA_GFX_RB_CNTL_RB_ENABLE_MASK
            | (u32::from(vmid & 0xF) << SDMA_GFX_RB_CNTL_RB_VMID_SHIFT);
        bus.write32(MM_SDMA0_GFX_RB_CNTL, rb_cntl)?;
        bus.write32(MM_SDMA0_F32_CNTL, 0)
    }

    fn disable_sdma_v3_hw(&self, bus: &mut impl MmioBus) {
        let _ = bus.write32(MM_SDMA0_GFX_IB_CNTL, 0);
        let _ = bus.write32(MM_SDMA0_GFX_DOORBELL, 0);
        let _ = bus.write32(MM_SDMA0_GFX_RB_CNTL, 0);
        let _ = bus.write32(MM_SDMA0_F32_CNTL, SDMA_F32_CNTL_HALT_MASK);
    }

    /// Rolls back partial hardware & software initialization in strict reverse IP order
    /// (`GfxMec -> SdmaV3 -> IhV3 -> GmcV8 -> Ucode -> Mmio -> Pci`) so failed bring-up
    /// leaves zero leaked state.
    fn rollback_partial_init(&mut self, bus: &mut impl MmioBus) {
        if self.ip_status.gfx_mec_hw {
            let _ = bus.write32(
                MM_CP_MEC_CNTL,
                CP_MEC_CNTL_MEC_ME1_HALT_MASK | CP_MEC_CNTL_MEC_ME2_HALT_MASK,
            );
            self.mec_ring = None;
            self.ip_status.gfx_mec_hw = false;
        }
        if self.ip_status.sdma_hw {
            self.disable_sdma_v3_hw(bus);
            self.sdma_ring = None;
            self.ip_status.sdma_hw = false;
        }
        if self.ip_status.ih_hw {
            self.disable_ih_v3_hw(bus);
            self.ih_cursor = None;
            self.ip_status.ih_hw = false;
        }
        if self.ip_status.gmc_hw {
            let _ = bus.write32(MM_VM_CONTEXT1_CNTL, 0);
            if self.gpuvm_active {
                let _ = self.bo_table.teardown_all(&mut self.gpuvm);
                self.gpuvm.clear_all_on_vram_lost();
                self.gpuvm_active = false;
            }
            self.ip_status.gmc_hw = false;
        }
        let _ = self.sync_table.teardown_all();
        self.scheduler = QueueScheduler::new();
        self.mec_fw_version = 0;
        self.sdma_fw_version = 0;
        self.rlc_fw_version = 0;
        self.ip_status.ucode_ok = false;
        self.ip_status.mmio_ok = false;
        self.ip_status.pci_ok = false;
        self.hal = None;
        self.variant = None;
        self.config = None;
        self.state = DeviceLifecycleState::Stopped;
    }

    /// Cleanly suspends active GPU engines (`Operational -> Suspending`) after ensuring
    /// no hardware fences remain in flight.
    pub fn suspend(&mut self, bus: &mut impl MmioBus) -> DriverResult<()> {
        if self.state != DeviceLifecycleState::Operational {
            return Err(DriverError::InvalidArgument);
        }
        if self.sdma_fences.pending_count() > 0 || self.mec_fences.pending_count() > 0 {
            return Err(DriverError::PermissionDenied);
        }
        bus.write32(
            MM_CP_MEC_CNTL,
            CP_MEC_CNTL_MEC_ME1_HALT_MASK | CP_MEC_CNTL_MEC_ME2_HALT_MASK,
        )?;
        self.disable_sdma_v3_hw(bus);
        self.disable_ih_v3_hw(bus);
        self.ip_status.gfx_mec_hw = false;
        self.ip_status.sdma_hw = false;
        self.ip_status.ih_hw = false;
        self.state = DeviceLifecycleState::Suspending;
        Ok(())
    }

    /// Resumes suspended engines (`Suspending -> Operational`) in forward IP order.
    pub fn resume(&mut self, bus: &mut impl MmioBus) -> DriverResult<()> {
        if self.state != DeviceLifecycleState::Suspending {
            return Err(DriverError::InvalidArgument);
        }
        let cfg = self.config.ok_or(DriverError::NotInitialized)?;
        self.program_gmc_v8_hw(bus, cfg.vmid, cfg.pd_phys_base)?;
        if self.gpuvm_active {
            let _ = self.gpuvm.flush_tlb(bus)?;
        }
        self.enable_ih_v3_hw(bus, cfg.ih_ring_gpu_addr)?;
        self.ip_status.ih_hw = true;
        self.enable_sdma_v3_hw(bus, cfg.vmid, cfg.sdma_ring_gpu_addr)?;
        self.ip_status.sdma_hw = true;
        bus.write32(MM_CP_MEC_CNTL, 0)?;
        self.ip_status.gfx_mec_hw = true;
        self.state = DeviceLifecycleState::Operational;
        Ok(())
    }

    /// Cleanly shuts down the Polaris 10 device (`Operational | Suspending | Resetting -> Stopped`)
    /// in strict reverse IP order, releasing all BOs, mappings, syncobjs, and hardware enables.
    pub fn shutdown(&mut self, bus: &mut impl MmioBus) -> DriverResult<BoTeardownSummary> {
        if matches!(
            self.state,
            DeviceLifecycleState::Unprobed | DeviceLifecycleState::Stopped
        ) {
            return Err(DriverError::NotInitialized);
        }
        let summary = if self.gpuvm_active {
            self.bo_table.teardown_all(&mut self.gpuvm)
        } else {
            BoTeardownSummary {
                bos_freed: 0,
                mappings_unmapped: 0,
                vram_bos_invalidated: 0,
            }
        };
        self.rollback_partial_init(bus);
        Ok(summary)
    }

    fn ensure_operational(&self) -> DriverResult<PolarisDeviceConfig> {
        if self.state != DeviceLifecycleState::Operational {
            return Err(DriverError::NotInitialized);
        }
        if !self.recovery.can_accept_submission() {
            return Err(DriverError::DeviceLost);
        }
        self.config.ok_or(DriverError::NotInitialized)
    }

    /// Registers a GPU execution context in `QueueScheduler`.
    pub fn register_context(
        &mut self,
        context_id: u32,
        priority: ContextPriority,
    ) -> DriverResult<()> {
        let cfg = self.ensure_operational()?;
        self.scheduler
            .register_context(context_id, cfg.vmid, priority)
    }

    /// Allocates and registers a BO owned by `context_id`.
    pub fn create_bo(
        &mut self,
        context_id: u32,
        placement: BoPlacement,
        phys_addr: PhysAddr,
        size_bytes: u64,
    ) -> DriverResult<BufferHandle> {
        let _ = self.ensure_operational()?;
        self.bo_table
            .create_bo(context_id, placement, phys_addr, size_bytes)
    }

    /// Maps `handle` into GPUVM and flushes the hardware TLB over `bus`.
    pub fn map_bo_and_flush(
        &mut self,
        handle: BufferHandle,
        context_id: u32,
        va: GpuVa,
        flags: PteFlags,
        bus: &mut impl MmioBus,
    ) -> DriverResult<Option<TlbFlushReceipt>> {
        let _ = self.ensure_operational()?;
        if !self.gpuvm_active {
            return Err(DriverError::NotInitialized);
        }
        let _ = self
            .bo_table
            .map_bo(handle, context_id, va, flags, &mut self.gpuvm)?;
        self.gpuvm.flush_tlb(bus)
    }

    /// Releases one reference to `handle` (refusing premature free while fenced) and flushes TLB
    /// if the final reference unmapped the BO.
    pub fn release_bo_and_flush(
        &mut self,
        handle: BufferHandle,
        context_id: u32,
        bus: &mut impl MmioBus,
    ) -> DriverResult<u32> {
        if matches!(
            self.state,
            DeviceLifecycleState::Unprobed | DeviceLifecycleState::Stopped
        ) || !self.gpuvm_active
        {
            return Err(DriverError::NotInitialized);
        }
        let rem = self
            .bo_table
            .release_bo(handle, context_id, &mut self.gpuvm)?;
        if rem == 0 {
            let _ = self.gpuvm.flush_tlb(bus)?;
        }
        Ok(rem)
    }

    /// Creates a DRM-style timeline syncobj for cross-ring synchronization.
    pub fn create_syncobj(
        &mut self,
        context_id: u32,
        initial_point: u64,
    ) -> DriverResult<SyncObjHandle> {
        let _ = self.ensure_operational()?;
        self.sync_table.create(context_id, initial_point)
    }

    /// Enqueues a job in `QueueScheduler` for `context_id`.
    pub fn enqueue_job(
        &mut self,
        context_id: u32,
        ib_token: u64,
        ib_dwords: u32,
        now_ms: u64,
    ) -> DriverResult<ScheduledJob> {
        let _ = self.ensure_operational()?;
        self.scheduler
            .enqueue(context_id, ib_token, ib_dwords, now_ms)
    }

    /// Submits a validated SDMA v3.0 Indirect Buffer, pinning referenced BOs, recording fence &
    /// optional timeline signal, pushing to `SDMA0` ring, and writing `MM_SDMA0_GFX_RB_WPTR`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_sdma_ib(
        &mut self,
        context_id: u32,
        sdma_ib_va: GpuVa,
        sdma_ib: &[u32],
        referenced_bos: &[BufferHandle],
        wait_deps: &[TimelinePoint],
        signal_dep: Option<TimelinePoint>,
        now_ms: u64,
        timeout_ms: u64,
        bus: &mut impl MmioBus,
    ) -> DriverResult<DispatchReceipt> {
        let cfg = self.ensure_operational()?;
        if !self.sync_table.can_admit_job(wait_deps)? {
            return Err(DriverError::PermissionDenied);
        }
        let _ = validate_sdma_v3_ib(sdma_ib).map_err(|_| DriverError::InvalidArgument)?;
        if !self.gpuvm_active {
            return Err(DriverError::NotInitialized);
        }
        self.gpuvm
            .check_access(sdma_ib_va, (sdma_ib.len() as u64) * 4, true, false, false)?;

        let job =
            self.scheduler
                .enqueue(context_id, sdma_ib_va.raw(), sdma_ib.len() as u32, now_ms)?;
        let popped = self
            .scheduler
            .pop_next()
            .ok_or(DriverError::InvalidArgument)?;

        self.sdma_trap_ctx_counter = self.sdma_trap_ctx_counter.wrapping_add(1) & 0x0FFF_FFFF;
        let trap_ctx = if self.sdma_trap_ctx_counter == 0 {
            1
        } else {
            self.sdma_trap_ctx_counter
        };
        let fence = self
            .sdma_fences
            .emit(popped.context_id, now_ms, timeout_ms)?;

        let sdma_ring = self.sdma_ring.as_mut().ok_or(DriverError::NotInitialized)?;
        let (_, doorbell) = submit_sdma_indirect_job(
            sdma_ring,
            cfg.vmid,
            sdma_ib_va,
            sdma_ib,
            cfg.fence_writeback_va,
            fence.seq,
            trap_ctx,
        )?;
        bus.write32(MM_SDMA0_GFX_RB_WPTR, doorbell.wptr_value)?;

        for &bo_handle in referenced_bos {
            self.bo_table.pin_to_fence(
                bo_handle,
                context_id,
                PolarisRingKind::Sdma(0),
                fence.seq,
            )?;
        }
        if let Some(sig) = signal_dep {
            self.sync_table.bind_signal(
                sig.handle,
                sig.point,
                PolarisRingKind::Sdma(0),
                fence.seq,
            )?;
        }
        let _ = self.recovery.step(RecoveryEvent::Submit { context_id })?;
        if self.recovery.state() == RecoveryState::Submitted {
            let _ = self.recovery.step(RecoveryEvent::BeginExecution)?;
        }

        Ok(DispatchReceipt {
            job_id: popped.job_id,
            context_id: job.context_id,
            ring: PolarisRingKind::Sdma(0),
            fence,
            doorbell,
        })
    }

    /// Submits a validated PM4 compute dispatch Indirect Buffer to `ComputeMec(0)` only if
    /// all cross-ring `wait_deps` are already signaled (`Ready`).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_compute_ib(
        &mut self,
        context_id: u32,
        desc: &ComputeDispatchDesc<'_>,
        compute_ib: &[u32],
        referenced_bos: &[BufferHandle],
        wait_deps: &[TimelinePoint],
        signal_dep: Option<TimelinePoint>,
        now_ms: u64,
        timeout_ms: u64,
    ) -> DriverResult<DispatchReceipt> {
        let _cfg = self.ensure_operational()?;
        if !self.sync_table.can_admit_job(wait_deps)? {
            return Err(DriverError::PermissionDenied);
        }
        let decoded =
            validate_polaris_compute_ib(compute_ib).map_err(|_| DriverError::InvalidArgument)?;
        if !self.gpuvm_active {
            return Err(DriverError::NotInitialized);
        }
        self.gpuvm
            .check_access(desc.code_va, 256, true, false, true)?;
        if decoded.code_va != desc.code_va.raw() {
            return Err(DriverError::InvalidArgument);
        }

        let job = self.scheduler.enqueue(
            context_id,
            desc.code_va.raw(),
            compute_ib.len() as u32,
            now_ms,
        )?;
        let popped = self
            .scheduler
            .pop_next()
            .ok_or(DriverError::InvalidArgument)?;

        let fence = self
            .mec_fences
            .emit(popped.context_id, now_ms, timeout_ms)?;
        let mec_ring = self.mec_ring.as_mut().ok_or(DriverError::NotInitialized)?;
        let doorbell = mec_ring.push_packet(compute_ib)?;

        for &bo_handle in referenced_bos {
            self.bo_table.pin_to_fence(
                bo_handle,
                context_id,
                PolarisRingKind::ComputeMec(0),
                fence.seq,
            )?;
        }
        if let Some(sig) = signal_dep {
            self.sync_table.bind_signal(
                sig.handle,
                sig.point,
                PolarisRingKind::ComputeMec(0),
                fence.seq,
            )?;
        }
        let _ = self.recovery.step(RecoveryEvent::Submit { context_id })?;
        if self.recovery.state() == RecoveryState::Submitted {
            let _ = self.recovery.step(RecoveryEvent::BeginExecution)?;
        }

        Ok(DispatchReceipt {
            job_id: popped.job_id,
            context_id: job.context_id,
            ring: PolarisRingKind::ComputeMec(0),
            fence,
            doorbell,
        })
    }

    /// Consumes the next IH v3.0 Interrupt Vector entry and routes completions (`SDMA_TRAP`,
    /// `CP_EOP`) to fences, BO pins, and timeline syncobjs, or routes VM faults to GMC8 decoder
    /// + `RecoveryController`.
    pub fn poll_ih_event(
        &mut self,
        ih_ring_dwords: &[u32],
        wptr_bytes: u32,
        bus: &mut impl MmioBus,
    ) -> DriverResult<Option<IhPollOutcome>> {
        if self.state != DeviceLifecycleState::Operational {
            return Err(DriverError::NotInitialized);
        }
        let cursor = self.ih_cursor.as_mut().ok_or(DriverError::NotInitialized)?;
        let Some(iv) = cursor.pop_next(ih_ring_dwords, wptr_bytes)? else {
            return Ok(None);
        };
        bus.write32(MM_IH_RB_RPTR, cursor.rptr_bytes())?;

        if iv.source.is_fence_completion() {
            let summary = self.sync_table.process_ih_completion(
                iv,
                None,
                &mut self.sdma_fences,
                &mut self.mec_fences,
            )?;
            if let Some(s) = summary {
                let _ = self.bo_table.retire_fences(s.ring, s.hw_seq);
                if s.ring == PolarisRingKind::Sdma(0)
                    && let Some(ring) = self.sdma_ring.as_mut()
                {
                    let wptr_masked = (ring.wptr_monotonic() as u32) & ring.ptr_mask();
                    let _ = ring.update_hw_rptr(wptr_masked);
                } else if s.ring == PolarisRingKind::ComputeMec(0)
                    && let Some(ring) = self.mec_ring.as_mut()
                {
                    let wptr_masked = (ring.wptr_monotonic() as u32) & ring.ptr_mask();
                    let _ = ring.update_hw_rptr(wptr_masked);
                }
            }
            if self.sdma_fences.pending_count() == 0
                && self.mec_fences.pending_count() == 0
                && matches!(
                    self.recovery.state(),
                    RecoveryState::Submitted | RecoveryState::Running
                )
            {
                let _ = self.recovery.step(RecoveryEvent::AllFencesSignaled)?;
            }
            return Ok(Some(IhPollOutcome {
                iv,
                completion: summary,
                vm_fault: None,
            }));
        }

        if iv.source.is_vm_fault() {
            let fault_info = read_and_clear_gmc8_vm_fault(bus)?;
            let fault_vmid = fault_info.map_or(iv.vmid, |f| f.vmid);
            let guilty = if iv.pasid != 0 {
                Some(u32::from(iv.pasid))
            } else {
                None
            };
            let _ = self.recovery.step(RecoveryEvent::VmFault {
                src_id: iv.src_id,
                vmid: fault_vmid,
                guilty_context_id: guilty,
            })?;
            return Ok(Some(IhPollOutcome {
                iv,
                completion: None,
                vm_fault: fault_info,
            }));
        }

        Ok(Some(IhPollOutcome {
            iv,
            completion: None,
            vm_fault: None,
        }))
    }

    /// Executes full GPU fault recovery (`VmFaulted | TimedOut -> Resetting -> VramLost ->
    /// Recovered -> Operational`), banning `guilty_context_id`, canceling in-flight fences/syncs,
    /// wiping & re-programming GMC v8 GPUVM + rings, and preserving innocent contexts.
    pub fn recover_from_fault(
        &mut self,
        guilty_context_id: Option<u32>,
        vram_lost: bool,
        bus: &mut impl MmioBus,
    ) -> DriverResult<()> {
        if self.state != DeviceLifecycleState::Operational {
            return Err(DriverError::NotInitialized);
        }
        let cfg = self.config.ok_or(DriverError::NotInitialized)?;
        self.state = DeviceLifecycleState::Resetting;

        let _ = self.recovery.step(RecoveryEvent::StartReset)?;

        // Halt engines before resetting rings
        bus.write32(
            MM_CP_MEC_CNTL,
            CP_MEC_CNTL_MEC_ME1_HALT_MASK | CP_MEC_CNTL_MEC_ME2_HALT_MASK,
        )?;
        self.disable_sdma_v3_hw(bus);

        let _ = self.sdma_fences.cancel_inflight_on_reset(guilty_context_id);
        let _ = self.mec_fences.cancel_inflight_on_reset(guilty_context_id);
        let _ = self
            .sync_table
            .cancel_ring_bindings_on_reset(PolarisRingKind::Sdma(0));
        let _ = self
            .sync_table
            .cancel_ring_bindings_on_reset(PolarisRingKind::ComputeMec(0));

        if let Some(sdma) = self.sdma_ring.as_mut() {
            sdma.reset();
        }
        if let Some(mec) = self.mec_ring.as_mut() {
            mec.reset();
        }

        let _ = self
            .recovery
            .step(RecoveryEvent::ResetComplete { vram_lost })?;

        if !self.gpuvm_active {
            return Err(DriverError::NotInitialized);
        }
        if vram_lost {
            self.gpuvm.clear_all_on_vram_lost();
            let _ = self.bo_table.handle_vram_lost();
        } else {
            let _ = self.bo_table.cancel_all_fences_on_reset();
        }

        if let Some(guilty) = guilty_context_id {
            let _ = self.scheduler.ban_context(guilty);
            let _ = self
                .bo_table
                .teardown_context(guilty, &mut self.gpuvm, true)?;
            let _ = self.sync_table.teardown_context(guilty);
        }

        // Reprogram GMC v8 + IH + SDMA0 + MEC0 hardware state
        self.program_gmc_v8_hw(bus, cfg.vmid, cfg.pd_phys_base)?;
        let _ = self.gpuvm.flush_tlb(bus)?;
        self.enable_ih_v3_hw(bus, cfg.ih_ring_gpu_addr)?;
        self.enable_sdma_v3_hw(bus, cfg.vmid, cfg.sdma_ring_gpu_addr)?;
        bus.write32(MM_CP_MEC_CNTL, 0)?;

        if vram_lost {
            let _ = self.recovery.step(RecoveryEvent::VramReinitialized)?;
        }
        let _ = self.recovery.step(RecoveryEvent::AcknowledgeRecovered)?;
        self.state = DeviceLifecycleState::Operational;
        Ok(())
    }
}

impl<
    const RING_CAP: usize,
    const IH_BYTES: usize,
    const MAX_PT_BLOCKS: usize,
    const MAX_BOS: usize,
    const MAX_SYNCS: usize,
    const MAX_CTX: usize,
    const MAX_JOBS: usize,
> Default
    for PolarisDeviceController<
        RING_CAP,
        IH_BYTES,
        MAX_PT_BLOCKS,
        MAX_BOS,
        MAX_SYNCS,
        MAX_CTX,
        MAX_JOBS,
    >
{
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mmio::{MM_VM_INVALIDATE_RESPONSE, MockMmioBus};
    use crate::ucode::crc32_ieee;
    use amdrive_core::device::AMD_PCI_VENDOR_ID;
    use amdrive_core::{GpuArchitecture, IsaTarget, PciId};

    fn test_caps() -> DeviceCapabilities {
        DeviceCapabilities {
            pci: PciId {
                vendor_id: AMD_PCI_VENDOR_ID,
                device_id: 0x6FDF,
                revision_id: 0xE7,
                subsystem_vendor_id: 0x1DA2,
                subsystem_device_id: 0xE353,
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
            gtt_total_bytes: 16 * 1024 * 1024 * 1024,
            max_engine_clock_mhz: 1380,
            max_memory_clock_mhz: 2000,
            vm_address_bits: 40,
            page_size_bytes: 4096,
            num_cp_queues: 24,
            num_sdma_engines: 2,
        }
    }

    fn test_cfg() -> PolarisDeviceConfig {
        PolarisDeviceConfig {
            vmid: 2,
            pd_phys_base: PhysAddr::new(0x0000_0000_1000_0000),
            pt_pool_phys_base: PhysAddr::new(0x0000_0000_2000_0000),
            ih_ring_gpu_addr: PhysAddr::new(0x0000_0000_3000_0000),
            sdma_ring_gpu_addr: PhysAddr::new(0x0000_0000_3100_0000),
            fence_writeback_va: GpuVa::new(0x0000_0001_0080_0000),
            max_consecutive_resets: 2,
        }
    }

    fn synth_gfx_fw() -> [u8; 320] {
        let mut img = [0u8; 320];
        img[0..4].copy_from_slice(&320u32.to_le_bytes());
        img[4..8].copy_from_slice(&44u32.to_le_bytes());
        img[8..10].copy_from_slice(&1u16.to_le_bytes());
        img[12..14].copy_from_slice(&8u16.to_le_bytes());
        img[16..20].copy_from_slice(&0x0190u32.to_le_bytes());
        img[20..24].copy_from_slice(&64u32.to_le_bytes());
        img[24..28].copy_from_slice(&256u32.to_le_bytes());
        let crc = crc32_ieee(&img[32..]);
        img[28..32].copy_from_slice(&crc.to_le_bytes());
        img
    }

    fn synth_sdma_fw() -> [u8; 320] {
        let mut img = [0u8; 320];
        img[0..4].copy_from_slice(&320u32.to_le_bytes());
        img[4..8].copy_from_slice(&52u32.to_le_bytes());
        img[8..10].copy_from_slice(&1u16.to_le_bytes());
        img[10..12].copy_from_slice(&1u16.to_le_bytes());
        img[12..14].copy_from_slice(&3u16.to_le_bytes());
        img[14..16].copy_from_slice(&1u16.to_le_bytes());
        img[20..24].copy_from_slice(&64u32.to_le_bytes());
        img[24..28].copy_from_slice(&256u32.to_le_bytes());
        let crc = crc32_ieee(&img[32..]);
        img[28..32].copy_from_slice(&crc.to_le_bytes());
        img
    }

    fn synth_rlc_fw() -> [u8; 320] {
        let mut img = [0u8; 320];
        img[0..4].copy_from_slice(&320u32.to_le_bytes());
        img[4..8].copy_from_slice(&104u32.to_le_bytes());
        img[8..10].copy_from_slice(&2u16.to_le_bytes());
        img[12..14].copy_from_slice(&8u16.to_le_bytes());
        img[20..24].copy_from_slice(&64u32.to_le_bytes());
        img[24..28].copy_from_slice(&256u32.to_le_bytes());
        let crc = crc32_ieee(&img[32..]);
        img[28..32].copy_from_slice(&crc.to_le_bytes());
        img
    }

    #[test]
    fn failed_bringup_at_any_stage_rolls_back_without_leaking_hw_or_sw_state() {
        let mec = synth_gfx_fw();
        let sdma = synth_sdma_fw();
        let rlc = synth_rlc_fw();
        let ucode = PolarisUcodeSet {
            mec_fw: &mec,
            sdma_fw: &sdma,
            rlc_fw: &rlc,
        };

        for fault in [
            BringupFaultInjection::FailAtMmio,
            BringupFaultInjection::FailAtUcode,
            BringupFaultInjection::FailAtGmc,
            BringupFaultInjection::FailAtIh,
            BringupFaultInjection::FailAtSdma,
            BringupFaultInjection::FailAtGfxMec,
        ] {
            let mut dev = PolarisDeviceController::<64, 64, 4, 8, 8, 4, 8>::new();
            let mut bus = MockMmioBus::<64, 128>::new();
            bus.seed(MM_BIF_FB_EN, BIF_FB_EN_READ_MASK | BIF_FB_EN_WRITE_MASK)
                .expect("seed fb_en");
            bus.seed(MM_VM_INVALIDATE_RESPONSE, 1u32 << 2)
                .expect("seed tlb ack");

            let res = dev.bring_up(test_caps(), test_cfg(), ucode, &mut bus, fault);
            assert_eq!(res, Err(DriverError::IoFailure));
            assert_eq!(dev.state(), DeviceLifecycleState::Stopped);
            assert_eq!(dev.ip_status(), IpBlockStatus::EMPTY);
            assert!(dev.hal().is_none());
            assert!(dev.gpuvm().is_none());
            assert!(dev.sdma_ring().is_none());
            assert!(dev.mec_ring().is_none());
            assert_eq!(bus.peek(MM_IH_RB_CNTL), 0);
            assert_eq!(bus.peek(MM_SDMA0_GFX_RB_CNTL), 0);
            assert_eq!(bus.peek(MM_VM_CONTEXT1_CNTL), 0);
        }
    }

    #[test]
    fn bringup_suspend_resume_and_clean_shutdown_succeed() {
        let mec = synth_gfx_fw();
        let sdma = synth_sdma_fw();
        let rlc = synth_rlc_fw();
        let ucode = PolarisUcodeSet {
            mec_fw: &mec,
            sdma_fw: &sdma,
            rlc_fw: &rlc,
        };
        let mut dev = PolarisDeviceController::<64, 64, 4, 8, 8, 4, 8>::new();
        let mut bus = MockMmioBus::<64, 128>::new();
        bus.seed(MM_BIF_FB_EN, BIF_FB_EN_READ_MASK | BIF_FB_EN_WRITE_MASK)
            .expect("seed fb_en");
        bus.seed(MM_VM_INVALIDATE_RESPONSE, 1u32 << 2)
            .expect("seed tlb ack");

        dev.bring_up(
            test_caps(),
            test_cfg(),
            ucode,
            &mut bus,
            BringupFaultInjection::None,
        )
        .expect("bring_up");
        assert_eq!(dev.state(), DeviceLifecycleState::Operational);
        assert_eq!(bus.peek(MM_CP_MEC_CNTL), 0);

        dev.suspend(&mut bus).expect("suspend");
        assert_eq!(dev.state(), DeviceLifecycleState::Suspending);
        assert_ne!(bus.peek(MM_CP_MEC_CNTL), 0);
        assert_eq!(bus.peek(MM_IH_RB_CNTL), 0);

        dev.resume(&mut bus).expect("resume");
        assert_eq!(dev.state(), DeviceLifecycleState::Operational);
        assert_eq!(bus.peek(MM_CP_MEC_CNTL), 0);
        assert_ne!(bus.peek(MM_IH_RB_CNTL), 0);

        let _summary = dev.shutdown(&mut bus).expect("shutdown");
        assert_eq!(dev.state(), DeviceLifecycleState::Stopped);
        assert_eq!(dev.ip_status(), IpBlockStatus::EMPTY);
    }
}
