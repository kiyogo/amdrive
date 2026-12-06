//! Typed mockable MMIO abstraction and verified AMD Polaris 10 (`gfx803`)
//! register specification (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Every DWORD register offset and bitfield mask/shift in this module is
//! verified verbatim against `torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790`:
//! - `drivers/gpu/drm/amd/include/asic_reg/gmc/gmc_8_1_d.h` & `gmc_8_1_sh_mask.h`
//! - `drivers/gpu/drm/amd/include/asic_reg/gca/gfx_8_0_d.h` & `gfx_8_0_sh_mask.h`
//! - `drivers/gpu/drm/amd/include/asic_reg/oss/oss_3_0_d.h` & `oss_3_0_sh_mask.h`
//! - `drivers/gpu/drm/amd/include/asic_reg/bif/bif_5_0_d.h` & `bif_5_0_sh_mask.h`
//! - `drivers/gpu/drm/amd/amdgpu/gmc_v8_0.c` (`gmc_v8_0_process_interrupt`, `gmc_v8_0_vm_decode_fault`)
//!
//! Note: AMDGPU `mm*` constants are 32-bit DWORD register indices into the PCIe
//! MMIO aperture (BAR5 on Polaris 10); the corresponding byte offset is `dword * 4`.

use amdrive_core::{DriverError, DriverResult, GpuVa, PhysAddr};

use crate::vm::{GPU_PAGE_SHIFT, GPU_PAGE_SIZE, POLARIS_MAX_VA_BITS};

/// Strongly-typed 32-bit DWORD register offset into Polaris 10 MMIO BAR space.
///
/// Prevents accidentally passing byte offsets, GPU virtual addresses, or raw
/// values into MMIO read/write calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct RegOffset(u32);

impl RegOffset {
    /// Creates a typed MMIO register offset from an AMDGPU `mm*` DWORD index.
    #[inline]
    pub const fn new(dword_offset: u32) -> Self {
        Self(dword_offset)
    }

    /// Returns the raw 32-bit DWORD register index (`mm*` constant).
    #[inline]
    pub const fn dword(self) -> u32 {
        self.0
    }

    /// Returns the byte offset inside the PCIe MMIO BAR (`dword_offset * 4`).
    #[inline]
    pub const fn byte_offset(self) -> u64 {
        (self.0 as u64) << 2
    }

    /// Returns a register offset shifted by `delta_dwords` DWORDs.
    #[inline]
    pub const fn add_dwords(self, delta_dwords: u32) -> Option<Self> {
        match self.0.checked_add(delta_dwords) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
}

// ============================================================================
// Verified Polaris 10 / VI DWORD Register Offsets (torvalds/linux@693c2e04)
// ============================================================================

// --- BIF v5.0 (`include/asic_reg/bif/bif_5_0_d.h`) ---
pub const MM_MM_INDEX: RegOffset = RegOffset::new(0x0000);
pub const MM_MM_DATA: RegOffset = RegOffset::new(0x0001);
pub const MM_MM_INDEX_HI: RegOffset = RegOffset::new(0x0006);
pub const MM_PCIE_INDEX_2: RegOffset = RegOffset::new(0x000C);
pub const MM_PCIE_INDEX: RegOffset = RegOffset::new(0x000E);
pub const MM_BIF_DOORBELL_APER_EN: RegOffset = RegOffset::new(0x1501);
pub const MM_BIF_FB_EN: RegOffset = RegOffset::new(0x1524);

// --- GCA / GFX v8.0 (`include/asic_reg/gca/gfx_8_0_d.h`) ---
pub const MM_GRBM_STATUS2: RegOffset = RegOffset::new(0x2002);
pub const MM_GRBM_STATUS: RegOffset = RegOffset::new(0x2004);
pub const MM_GRBM_STATUS_SE0: RegOffset = RegOffset::new(0x2005);
pub const MM_GRBM_STATUS_SE1: RegOffset = RegOffset::new(0x2006);
pub const MM_GRBM_SOFT_RESET: RegOffset = RegOffset::new(0x2008);
pub const MM_GRBM_STATUS_SE2: RegOffset = RegOffset::new(0x200E);
pub const MM_GRBM_STATUS_SE3: RegOffset = RegOffset::new(0x200F);
/// Command Processor Micro Engine Compute Control (`gfx_8_0_d.h:357`).
pub const MM_CP_MEC_CNTL: RegOffset = RegOffset::new(0x208D);
/// Hardware Queue Descriptor active flag (`gfx_8_0_d.h:632`).
pub const MM_CP_HQD_ACTIVE: RegOffset = RegOffset::new(0x3247);
/// Hardware Queue Descriptor VMID assignment (`gfx_8_0_d.h`).
pub const MM_CP_HQD_VMID: RegOffset = RegOffset::new(0x3248);
/// Hardware Queue Descriptor pipe priority (`gfx_8_0_d.h`).
pub const MM_CP_HQD_PIPE_PRIORITY: RegOffset = RegOffset::new(0x324A);
/// Hardware Queue Descriptor queue priority (`gfx_8_0_d.h`).
pub const MM_CP_HQD_QUEUE_PRIORITY: RegOffset = RegOffset::new(0x324B);
/// Hardware Queue Descriptor packet queue base address low (`gfx_8_0_d.h`).
pub const MM_CP_HQD_PQ_BASE: RegOffset = RegOffset::new(0x324D);
/// Hardware Queue Descriptor packet queue base address high (`gfx_8_0_d.h`).
pub const MM_CP_HQD_PQ_BASE_HI: RegOffset = RegOffset::new(0x324E);
/// Hardware Queue Descriptor packet queue read pointer (`gfx_8_0_d.h`).
pub const MM_CP_HQD_PQ_RPTR: RegOffset = RegOffset::new(0x324F);
/// Hardware Queue Descriptor packet queue doorbell control (`gfx_8_0_d.h`).
pub const MM_CP_HQD_PQ_DOORBELL_CONTROL: RegOffset = RegOffset::new(0x3254);
/// Hardware Queue Descriptor packet queue write pointer (`gfx_8_0_d.h`).
pub const MM_CP_HQD_PQ_WPTR: RegOffset = RegOffset::new(0x3255);
/// Hardware Queue Descriptor packet queue control (`gfx_8_0_d.h`).
pub const MM_CP_HQD_PQ_CONTROL: RegOffset = RegOffset::new(0x3256);
/// Hardware Queue Descriptor dequeue/preempt request (`gfx_8_0_d.h`).
pub const MM_CP_HQD_DEQUEUE_REQUEST: RegOffset = RegOffset::new(0x325D);

// --- GMC v8.1 (`include/asic_reg/gmc/gmc_8_1_d.h`) ---
pub const MM_VM_L2_CNTL: RegOffset = RegOffset::new(0x0500);
pub const MM_VM_L2_CNTL2: RegOffset = RegOffset::new(0x0501);
pub const MM_VM_L2_CNTL3: RegOffset = RegOffset::new(0x0502);
pub const MM_VM_CONTEXT0_CNTL: RegOffset = RegOffset::new(0x0504);
pub const MM_VM_CONTEXT1_CNTL: RegOffset = RegOffset::new(0x0505);
pub const MM_VM_CONTEXT0_CNTL2: RegOffset = RegOffset::new(0x050C);
pub const MM_VM_CONTEXT1_CNTL2: RegOffset = RegOffset::new(0x050D);
/// Base register for VMIDs `8..=15` (`0x050E + (vmid - 8)`).
pub const MM_VM_CONTEXT8_PAGE_TABLE_BASE_ADDR: RegOffset = RegOffset::new(0x050E);
pub const MM_VM_INVALIDATE_REQUEST: RegOffset = RegOffset::new(0x051E);
pub const MM_VM_INVALIDATE_RESPONSE: RegOffset = RegOffset::new(0x051F);
pub const MM_VM_CONTEXTS_DISABLE: RegOffset = RegOffset::new(0x0535);
pub const MM_VM_CONTEXT0_PROTECTION_FAULT_STATUS: RegOffset = RegOffset::new(0x0536);
pub const MM_VM_CONTEXT1_PROTECTION_FAULT_STATUS: RegOffset = RegOffset::new(0x0537);
pub const MM_VM_CONTEXT0_PROTECTION_FAULT_MCCLIENT: RegOffset = RegOffset::new(0x0538);
pub const MM_VM_CONTEXT1_PROTECTION_FAULT_MCCLIENT: RegOffset = RegOffset::new(0x0539);
pub const MM_VM_CONTEXT0_PROTECTION_FAULT_ADDR: RegOffset = RegOffset::new(0x053E);
pub const MM_VM_CONTEXT1_PROTECTION_FAULT_ADDR: RegOffset = RegOffset::new(0x053F);
pub const MM_VM_CONTEXT0_PROTECTION_FAULT_DEFAULT_ADDR: RegOffset = RegOffset::new(0x0546);
pub const MM_VM_CONTEXT1_PROTECTION_FAULT_DEFAULT_ADDR: RegOffset = RegOffset::new(0x0547);
/// Base register for VMIDs `0..=7` (`0x054F + vmid`).
pub const MM_VM_CONTEXT0_PAGE_TABLE_BASE_ADDR: RegOffset = RegOffset::new(0x054F);
pub const MM_VM_CONTEXT1_PAGE_TABLE_BASE_ADDR: RegOffset = RegOffset::new(0x0550);
pub const MM_VM_CONTEXT0_PAGE_TABLE_START_ADDR: RegOffset = RegOffset::new(0x0557);
pub const MM_VM_CONTEXT1_PAGE_TABLE_START_ADDR: RegOffset = RegOffset::new(0x0558);
pub const MM_VM_CONTEXT0_PAGE_TABLE_END_ADDR: RegOffset = RegOffset::new(0x055F);
pub const MM_VM_CONTEXT1_PAGE_TABLE_END_ADDR: RegOffset = RegOffset::new(0x0560);
pub const MM_VM_L2_CNTL4: RegOffset = RegOffset::new(0x0578);
pub const MM_MC_VM_FB_LOCATION: RegOffset = RegOffset::new(0x0809);

// --- OSS v3.0: SRBM, IH v3.0, SDMA0 & SDMA1 (`include/asic_reg/oss/oss_3_0_d.h`) ---
/// SRBM GFX/MEC `(me, pipe, queue, vmid)` register bank selector (`oss_3_0_d.h`).
pub const MM_SRBM_GFX_CNTL: RegOffset = RegOffset::new(0x0391);
pub const MM_SRBM_STATUS2: RegOffset = RegOffset::new(0x0393);
pub const MM_SRBM_STATUS: RegOffset = RegOffset::new(0x0394);
pub const MM_SRBM_STATUS3: RegOffset = RegOffset::new(0x0395);
pub const MM_SRBM_SOFT_RESET: RegOffset = RegOffset::new(0x0398);

pub const MM_IH_RB_CNTL: RegOffset = RegOffset::new(0x0E30);
pub const MM_IH_RB_BASE: RegOffset = RegOffset::new(0x0E31);
pub const MM_IH_RB_RPTR: RegOffset = RegOffset::new(0x0E32);
pub const MM_IH_RB_WPTR: RegOffset = RegOffset::new(0x0E33);
pub const MM_IH_RB_WPTR_ADDR_HI: RegOffset = RegOffset::new(0x0E34);
pub const MM_IH_RB_WPTR_ADDR_LO: RegOffset = RegOffset::new(0x0E35);
pub const MM_IH_DOORBELL_RPTR: RegOffset = RegOffset::new(0x0E42);

/// DWORD stride between SDMA0 (`0x34xx`) and SDMA1 (`0x36xx`) register banks on VI/Polaris 10.
pub const SDMA_ENGINE_REG_STRIDE: u32 = 0x0200;

pub const MM_SDMA0_CNTL: RegOffset = RegOffset::new(0x3404);
pub const MM_SDMA0_F32_CNTL: RegOffset = RegOffset::new(0x3412);
pub const MM_SDMA0_GFX_RB_CNTL: RegOffset = RegOffset::new(0x3480);
pub const MM_SDMA0_GFX_RB_BASE: RegOffset = RegOffset::new(0x3481);
pub const MM_SDMA0_GFX_RB_BASE_HI: RegOffset = RegOffset::new(0x3482);
pub const MM_SDMA0_GFX_RB_RPTR: RegOffset = RegOffset::new(0x3483);
pub const MM_SDMA0_GFX_RB_WPTR: RegOffset = RegOffset::new(0x3484);
pub const MM_SDMA0_GFX_IB_CNTL: RegOffset = RegOffset::new(0x348A);
pub const MM_SDMA0_GFX_DOORBELL: RegOffset = RegOffset::new(0x3492);

pub const MM_SDMA1_CNTL: RegOffset = RegOffset::new(0x3604);
pub const MM_SDMA1_F32_CNTL: RegOffset = RegOffset::new(0x3612);
pub const MM_SDMA1_GFX_RB_CNTL: RegOffset = RegOffset::new(0x3680);
pub const MM_SDMA1_GFX_RB_BASE: RegOffset = RegOffset::new(0x3681);
pub const MM_SDMA1_GFX_RB_BASE_HI: RegOffset = RegOffset::new(0x3682);
pub const MM_SDMA1_GFX_RB_RPTR: RegOffset = RegOffset::new(0x3683);
pub const MM_SDMA1_GFX_RB_WPTR: RegOffset = RegOffset::new(0x3684);
pub const MM_SDMA1_GFX_IB_CNTL: RegOffset = RegOffset::new(0x368A);
pub const MM_SDMA1_GFX_DOORBELL: RegOffset = RegOffset::new(0x3692);

// ============================================================================
// Verified Bitfield Masks & Shifts (`*_sh_mask.h`, torvalds/linux@693c2e04)
// ============================================================================

/// `BIF_FB_EN` bitfields (`bif_5_0_sh_mask.h`).
pub const BIF_FB_EN_READ_MASK: u32 = 0x0000_0001;
pub const BIF_FB_EN_WRITE_MASK: u32 = 0x0000_0002;

/// `GRBM_STATUS` & `CP_MEC_CNTL` bitfields (`gfx_8_0_sh_mask.h`).
pub const GRBM_STATUS_SPI_BUSY_MASK: u32 = 0x0040_0000;
pub const GRBM_STATUS_CP_COHERENCY_BUSY_MASK: u32 = 0x1000_0000;
pub const GRBM_STATUS_CP_BUSY_MASK: u32 = 0x2000_0000;
pub const GRBM_STATUS_GUI_ACTIVE_MASK: u32 = 0x8000_0000;
/// `CP_MEC_CNTL__MEC_ME2_HALT_MASK` (`gfx_8_0_sh_mask.h:2767`).
pub const CP_MEC_CNTL_MEC_ME2_HALT_MASK: u32 = 0x1000_0000;
/// `CP_MEC_CNTL__MEC_ME1_HALT_MASK` (`gfx_8_0_sh_mask.h:2771`).
pub const CP_MEC_CNTL_MEC_ME1_HALT_MASK: u32 = 0x4000_0000;

/// `CP_HQD_*` bitfields (`gfx_8_0_sh_mask.h`, `torvalds/linux@693c2e04`).
pub const CP_HQD_ACTIVE_MASK: u32 = 0x0000_0001;
pub const CP_HQD_VMID_MASK: u32 = 0x0000_000F;
pub const CP_HQD_PIPE_PRIORITY_MASK: u32 = 0x0000_0003;
pub const CP_HQD_QUEUE_PRIORITY_MASK: u32 = 0x0000_000F;
pub const CP_HQD_PQ_DOORBELL_CONTROL_OFFSET_MASK: u32 = 0x007F_FFFC;
pub const CP_HQD_PQ_DOORBELL_CONTROL_OFFSET_SHIFT: u32 = 2;
pub const CP_HQD_PQ_DOORBELL_CONTROL_EN_MASK: u32 = 0x4000_0000;
pub const CP_HQD_DEQUEUE_REQUEST_MASK: u32 = 0x0000_0007;
pub const CP_HQD_DEQUEUE_REQUEST_RESET_WAVES: u32 = 0x0000_0002;
pub const CP_HQD_DEQUEUE_REQUEST_DRAIN_WAVES: u32 = 0x0000_0001;

/// `SRBM_GFX_CNTL` bitfields (`oss_3_0_sh_mask.h`, `torvalds/linux@693c2e04`).
pub const SRBM_GFX_CNTL_PIPEID_SHIFT: u32 = 0;
pub const SRBM_GFX_CNTL_MEID_SHIFT: u32 = 2;
pub const SRBM_GFX_CNTL_VMID_SHIFT: u32 = 4;
pub const SRBM_GFX_CNTL_QUEUEID_SHIFT: u32 = 8;

/// Encodes `MM_SRBM_GFX_CNTL` for selecting `(me_id, pipe_id, queue_id, vmid)`.
#[inline]
pub const fn encode_srbm_gfx_cntl(me_id: u8, pipe_id: u8, queue_id: u8, vmid: u8) -> u32 {
    ((pipe_id as u32 & 0x3) << SRBM_GFX_CNTL_PIPEID_SHIFT)
        | ((me_id as u32 & 0x3) << SRBM_GFX_CNTL_MEID_SHIFT)
        | ((vmid as u32 & 0xF) << SRBM_GFX_CNTL_VMID_SHIFT)
        | ((queue_id as u32 & 0x7) << SRBM_GFX_CNTL_QUEUEID_SHIFT)
}

/// `SRBM_STATUS` bitfields (`oss_3_0_sh_mask.h`).
pub const SRBM_STATUS_GRBM_RQ_PENDING_MASK: u32 = 0x0000_0020;
pub const SRBM_STATUS_VMC_BUSY_MASK: u32 = 0x0000_0100;
pub const SRBM_STATUS_IH_BUSY_MASK: u32 = 0x0002_0000;
pub const SRBM_STATUS_BIF_BUSY_MASK: u32 = 0x2000_0000;

/// `IH_RB_CNTL` & `IH_RB_WPTR` bitfields (`oss_3_0_sh_mask.h`).
pub const IH_RB_CNTL_RB_ENABLE_MASK: u32 = 0x0000_0001;
pub const IH_RB_CNTL_RB_SIZE_MASK: u32 = 0x0000_003E;
pub const IH_RB_CNTL_RB_SIZE_SHIFT: u32 = 1;
pub const IH_RB_CNTL_WPTR_WRITEBACK_ENABLE_MASK: u32 = 0x0000_0100;
pub const IH_RB_CNTL_ENABLE_INTR_MASK: u32 = 0x0002_0000;
pub const IH_RB_CNTL_RPTR_REARM_MASK: u32 = 0x0020_0000;
pub const IH_RB_CNTL_WPTR_OVERFLOW_CLEAR_MASK: u32 = 0x8000_0000;
pub const IH_RB_WPTR_RB_OVERFLOW_MASK: u32 = 0x0000_0001;

/// `SDMA0_F32_CNTL`, `SDMA0_GFX_RB_CNTL`, `SDMA0_GFX_IB_CNTL`, `SDMA0_GFX_DOORBELL` bitfields (`oss_3_0_sh_mask.h`).
pub const SDMA_F32_CNTL_HALT_MASK: u32 = 0x0000_0001;
pub const SDMA_GFX_RB_CNTL_RB_ENABLE_MASK: u32 = 0x0000_0001;
pub const SDMA_GFX_RB_CNTL_RB_SIZE_MASK: u32 = 0x0000_003E;
pub const SDMA_GFX_RB_CNTL_RB_SIZE_SHIFT: u32 = 1;
pub const SDMA_GFX_RB_CNTL_RPTR_WRITEBACK_ENABLE_MASK: u32 = 0x0000_1000;
pub const SDMA_GFX_RB_CNTL_RB_VMID_MASK: u32 = 0x0F00_0000;
pub const SDMA_GFX_RB_CNTL_RB_VMID_SHIFT: u32 = 24;
pub const SDMA_GFX_IB_CNTL_IB_ENABLE_MASK: u32 = 0x0000_0001;
pub const SDMA_GFX_DOORBELL_ENABLE_MASK: u32 = 0x1000_0000;

/// `VM_CONTEXT1_PROTECTION_FAULT_STATUS` bitfields (`gmc_8_1_sh_mask.h`).
pub const VM_FAULT_STATUS_PROTECTIONS_MASK: u32 = 0x0000_00FF;
pub const VM_FAULT_STATUS_PROTECTIONS_SHIFT: u32 = 0;
pub const VM_FAULT_STATUS_MEMORY_CLIENT_ID_MASK: u32 = 0x001F_F000;
pub const VM_FAULT_STATUS_MEMORY_CLIENT_ID_SHIFT: u32 = 12;
pub const VM_FAULT_STATUS_MEMORY_CLIENT_RW_MASK: u32 = 0x0100_0000;
pub const VM_FAULT_STATUS_MEMORY_CLIENT_RW_SHIFT: u32 = 24;
pub const VM_FAULT_STATUS_VMID_MASK: u32 = 0x1E00_0000;
pub const VM_FAULT_STATUS_VMID_SHIFT: u32 = 25;
pub const VM_FAULT_STATUS_ATOMIC_MASK: u32 = 0x2000_0000;
pub const VM_FAULT_STATUS_ATOMIC_SHIFT: u32 = 29;

/// `VM_CONTEXT1_CNTL` bitfields (`gmc_8_1_sh_mask.h`).
pub const VM_CONTEXT1_CNTL_ENABLE_CONTEXT_MASK: u32 = 0x0000_0001;
pub const VM_CONTEXT1_CNTL_PAGE_TABLE_DEPTH_SHIFT: u32 = 1;
pub const VM_CONTEXT1_CNTL_PAGE_TABLE_BLOCK_SIZE_SHIFT: u32 = 24;

/// Returns the verified GMC v8 `VM_CONTEXT<vmid>_PAGE_TABLE_BASE_ADDR` register offset.
///
/// Matches `gmc_v8_0.c:629-632`:
/// - `vmid in 0..=7`: `mmVM_CONTEXT0_PAGE_TABLE_BASE_ADDR + vmid` (`0x054F..=0x0556`)
/// - `vmid in 8..=15`: `mmVM_CONTEXT8_PAGE_TABLE_BASE_ADDR + (vmid - 8)` (`0x050E..=0x0515`)
pub fn vm_context_pt_base_reg(vmid: u8) -> DriverResult<RegOffset> {
    if vmid < 8 {
        MM_VM_CONTEXT0_PAGE_TABLE_BASE_ADDR
            .add_dwords(u32::from(vmid))
            .ok_or(DriverError::InvalidArgument)
    } else if vmid < 16 {
        MM_VM_CONTEXT8_PAGE_TABLE_BASE_ADDR
            .add_dwords(u32::from(vmid - 8))
            .ok_or(DriverError::InvalidArgument)
    } else {
        Err(DriverError::InvalidArgument)
    }
}

/// Maps an SDMA0 register offset to SDMA engine `0` or `1` (`+ 0x0200` DWORDs for SDMA1).
pub fn sdma_engine_reg(engine: u8, sdma0_reg: RegOffset) -> DriverResult<RegOffset> {
    match engine {
        0 => Ok(sdma0_reg),
        1 => sdma0_reg
            .add_dwords(SDMA_ENGINE_REG_STRIDE)
            .ok_or(DriverError::InvalidArgument),
        _ => Err(DriverError::InvalidArgument),
    }
}

// ============================================================================
// Safe MMIO Trait & In-Memory Mock Implementation
// ============================================================================

/// Safe 32-bit MMIO bus interface for Polaris 10 register access.
///
/// Offline tests and simulations implement this with [`MockMmioBus`]; a future
/// isolated kernel adapter implements it over `ioremap`'d BAR5 MMIO memory.
pub trait MmioBus {
    /// Reads a 32-bit register at DWORD offset `reg`.
    fn read32(&self, reg: RegOffset) -> DriverResult<u32>;

    /// Writes a 32-bit register at DWORD offset `reg`.
    fn write32(&mut self, reg: RegOffset, value: u32) -> DriverResult<()>;

    /// Read-modify-write helper (`(old & !mask) | (value & mask)`), returning the written word.
    fn update32(&mut self, reg: RegOffset, mask: u32, value: u32) -> DriverResult<u32> {
        let cur = self.read32(reg)?;
        let next = (cur & !mask) | (value & mask);
        self.write32(reg, next)?;
        Ok(next)
    }
}

/// Recorded MMIO transaction for deterministic offline verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmioLogEntry {
    pub reg: RegOffset,
    pub value: u32,
}

/// Fixed-capacity `#![no_std]` in-memory MMIO register bank for offline testing
/// and full driver lifecycle simulation (zero heap allocation, zero raw pointers).
#[derive(Debug)]
pub struct MockMmioBus<const SLOTS: usize = 64, const LOG_CAP: usize = 128> {
    regs: [Option<(RegOffset, u32)>; SLOTS],
    write_log: [Option<MmioLogEntry>; LOG_CAP],
    write_log_len: usize,
    total_writes: u64,
}

impl<const SLOTS: usize, const LOG_CAP: usize> MockMmioBus<SLOTS, LOG_CAP> {
    /// Creates an empty zero-defaulted mock MMIO bus.
    pub const fn new() -> Self {
        Self {
            regs: [None; SLOTS],
            write_log: [None; LOG_CAP],
            write_log_len: 0,
            total_writes: 0,
        }
    }

    /// Seeds a simulated hardware register state (e.g. status or fault register)
    /// without recording it as a driver MMIO write.
    pub fn seed(&mut self, reg: RegOffset, value: u32) -> DriverResult<()> {
        for slot in self.regs.iter_mut().flatten() {
            if slot.0 == reg {
                slot.1 = value;
                return Ok(());
            }
        }
        let empty = self
            .regs
            .iter_mut()
            .find(|s| s.is_none())
            .ok_or(DriverError::OutOfMemory)?;
        *empty = Some((reg, value));
        Ok(())
    }

    /// Reads the current stored value directly without error (returns `0` if untouched).
    pub fn peek(&self, reg: RegOffset) -> u32 {
        for slot in self.regs.iter().flatten() {
            if slot.0 == reg {
                return slot.1;
            }
        }
        0
    }

    /// Total number of driver `write32` operations performed since creation.
    pub const fn total_writes(&self) -> u64 {
        self.total_writes
    }

    /// Returns the number of entries retained in the write audit log (capped at `LOG_CAP`).
    pub const fn write_log_len(&self) -> usize {
        self.write_log_len
    }

    /// Returns the `index`-th logged write, if present.
    pub fn write_log_entry(&self, index: usize) -> Option<MmioLogEntry> {
        if index < self.write_log_len {
            self.write_log[index]
        } else {
            None
        }
    }

    /// Clears the audit write log without erasing stored register state.
    pub fn clear_write_log(&mut self) {
        self.write_log = [None; LOG_CAP];
        self.write_log_len = 0;
    }

    /// Resets all stored registers, counters, and audit log entries in place.
    pub fn reset(&mut self) {
        self.regs.fill(None);
        self.write_log.fill(None);
        self.write_log_len = 0;
        self.total_writes = 0;
    }
}

impl<const SLOTS: usize, const LOG_CAP: usize> Default for MockMmioBus<SLOTS, LOG_CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const SLOTS: usize, const LOG_CAP: usize> MmioBus for MockMmioBus<SLOTS, LOG_CAP> {
    fn read32(&self, reg: RegOffset) -> DriverResult<u32> {
        Ok(self.peek(reg))
    }

    fn write32(&mut self, reg: RegOffset, value: u32) -> DriverResult<()> {
        self.seed(reg, value)?;
        self.total_writes = self.total_writes.saturating_add(1);
        if self.write_log_len < LOG_CAP {
            self.write_log[self.write_log_len] = Some(MmioLogEntry { reg, value });
            self.write_log_len += 1;
        }
        Ok(())
    }
}

// ============================================================================
// Polaris 10 / GMC v8 VM-Fault Register Decoder (`gmc_v8_0.c`)
// ============================================================================

/// Faulting memory transaction direction from `MEMORY_CLIENT_RW` (bit 24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gmc8FaultAccess {
    Read = 0,
    Write = 1,
}

/// Decoded Polaris 10 / GMC v8 `VM_CONTEXT1_PROTECTION_FAULT_{ADDR,STATUS}` snapshot.
///
/// Matches `gmc_v8_0_process_interrupt()` (`gmc_v8_0.c:1313-1368`) and
/// `gmc_v8_0_vm_decode_fault()` (`gmc_v8_0.c:959-977`) bit-for-bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gmc8VmFaultInfo {
    /// Raw 32-bit `mmVM_CONTEXT1_PROTECTION_FAULT_ADDR` register value (4 KiB page number).
    pub raw_addr: u32,
    /// Raw 32-bit `mmVM_CONTEXT1_PROTECTION_FAULT_STATUS` register value.
    pub raw_status: u32,
    /// Faulting 4 KiB-aligned GPU virtual address page (`(addr_reg as u64) << 12`).
    pub fault_va: GpuVa,
    /// 4-bit faulting VMID (`bits [28:25]`, `0..=15`).
    pub vmid: u8,
    /// 8-bit raw protection violation bitmask (`bits [7:0]`).
    pub protections: u8,
    /// Range / dummy / PDE0 / valid page fault (`(protections & 0x07) != 0`).
    pub prot_valid: bool,
    /// Read permission violation (`(protections & 0x08) != 0`).
    pub prot_read: bool,
    /// Write permission violation (`(protections & 0x10) != 0`).
    pub prot_write: bool,
    /// Execute permission violation (`(protections & 0x20) != 0`).
    pub prot_exec: bool,
    /// Memory access direction (`bit 24`: `0` = Read, `1` = Write).
    pub rw: Gmc8FaultAccess,
    /// 9-bit GMC memory client ID (`bits [20:12]`, `0..=511`).
    pub memory_client_id: u16,
    /// Atomic memory operation flag (`bit 29`).
    pub atomic: bool,
}

/// Decodes Polaris 10 GMC v8 `VM_CONTEXT1_PROTECTION_FAULT_ADDR` and
/// `VM_CONTEXT1_PROTECTION_FAULT_STATUS` registers into structured fault metadata.
#[inline]
pub const fn decode_gmc8_fault_status(addr_reg: u32, status_reg: u32) -> Gmc8VmFaultInfo {
    let protections = ((status_reg & VM_FAULT_STATUS_PROTECTIONS_MASK)
        >> VM_FAULT_STATUS_PROTECTIONS_SHIFT) as u8;
    let memory_client_id = ((status_reg & VM_FAULT_STATUS_MEMORY_CLIENT_ID_MASK)
        >> VM_FAULT_STATUS_MEMORY_CLIENT_ID_SHIFT) as u16;
    let is_write = (status_reg & VM_FAULT_STATUS_MEMORY_CLIENT_RW_MASK) != 0;
    let vmid = ((status_reg & VM_FAULT_STATUS_VMID_MASK) >> VM_FAULT_STATUS_VMID_SHIFT) as u8;
    let atomic = (status_reg & VM_FAULT_STATUS_ATOMIC_MASK) != 0;

    Gmc8VmFaultInfo {
        raw_addr: addr_reg,
        raw_status: status_reg,
        fault_va: GpuVa::new((addr_reg as u64) << GPU_PAGE_SHIFT),
        vmid,
        protections,
        prot_valid: (protections & 0x07) != 0,
        prot_read: (protections & 0x08) != 0,
        prot_write: (protections & 0x10) != 0,
        prot_exec: (protections & 0x20) != 0,
        rw: if is_write {
            Gmc8FaultAccess::Write
        } else {
            Gmc8FaultAccess::Read
        },
        memory_client_id,
        atomic,
    }
}

/// Encodes a synthetic `VM_CONTEXT1_PROTECTION_FAULT_STATUS` register word for
/// offline simulation and unit tests.
pub fn encode_gmc8_fault_status(
    vmid: u8,
    protections: u8,
    rw: Gmc8FaultAccess,
    memory_client_id: u16,
    atomic: bool,
) -> DriverResult<u32> {
    if vmid >= 16 || memory_client_id > 0x1FF {
        return Err(DriverError::InvalidArgument);
    }
    let mut word = u32::from(protections) << VM_FAULT_STATUS_PROTECTIONS_SHIFT;
    word |= u32::from(memory_client_id) << VM_FAULT_STATUS_MEMORY_CLIENT_ID_SHIFT;
    if rw == Gmc8FaultAccess::Write {
        word |= VM_FAULT_STATUS_MEMORY_CLIENT_RW_MASK;
    }
    word |= u32::from(vmid) << VM_FAULT_STATUS_VMID_SHIFT;
    if atomic {
        word |= VM_FAULT_STATUS_ATOMIC_MASK;
    }
    Ok(word)
}

/// Programs a VMID's root Page Directory physical base address (`pd_phys >> 12`)
/// into the verified GMC v8 `VM_CONTEXT<vmid>_PAGE_TABLE_BASE_ADDR` register.
pub fn program_vmid_page_table_base(
    bus: &mut impl MmioBus,
    vmid: u8,
    pd_phys: PhysAddr,
) -> DriverResult<()> {
    if !pd_phys.is_aligned(GPU_PAGE_SIZE) {
        return Err(DriverError::InvalidAlignment);
    }
    if pd_phys.raw() >= (1u64 << POLARIS_MAX_VA_BITS) {
        return Err(DriverError::OutOfBounds);
    }
    let reg = vm_context_pt_base_reg(vmid)?;
    let pfn = (pd_phys.raw() >> GPU_PAGE_SHIFT) as u32;
    bus.write32(reg, pfn)
}

/// Issues a GMC v8 GPU TLB invalidation for all VMIDs set in `vmid_mask` (bits `0..=15`)
/// and returns the readback from `mmVM_INVALIDATE_RESPONSE` (`gmc_v8_0.c:596-597, 621`).
pub fn trigger_vm_tlb_invalidate(bus: &mut impl MmioBus, vmid_mask: u16) -> DriverResult<u32> {
    if vmid_mask == 0 {
        return Err(DriverError::InvalidArgument);
    }
    bus.write32(MM_VM_INVALIDATE_REQUEST, u32::from(vmid_mask))?;
    bus.read32(MM_VM_INVALIDATE_RESPONSE)
}

/// Reads `MM_VM_CONTEXT1_PROTECTION_FAULT_{ADDR,STATUS}` from `bus`, clears the
/// latched fault via `MM_VM_CONTEXT1_CNTL2` bit 0 (`gmc_v8_0.c:1317`), and returns
/// the decoded fault if non-zero.
pub fn read_and_clear_gmc8_vm_fault(
    bus: &mut impl MmioBus,
) -> DriverResult<Option<Gmc8VmFaultInfo>> {
    let addr = bus.read32(MM_VM_CONTEXT1_PROTECTION_FAULT_ADDR)?;
    let status = bus.read32(MM_VM_CONTEXT1_PROTECTION_FAULT_STATUS)?;
    // Acknowledge / reset latched fault registers (matches `WREG32_P(mmVM_CONTEXT1_CNTL2, 1, ~1)`).
    bus.update32(MM_VM_CONTEXT1_CNTL2, 1, 1)?;
    if addr == 0 && status == 0 {
        return Ok(None);
    }
    Ok(Some(decode_gmc8_fault_status(addr, status)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verified_register_offsets_and_byte_addresses() {
        assert_eq!(MM_GRBM_STATUS.dword(), 0x2004);
        assert_eq!(MM_GRBM_STATUS.byte_offset(), 0x8010);
        assert_eq!(MM_SRBM_STATUS.dword(), 0x0394);
        assert_eq!(MM_VM_CONTEXT1_PROTECTION_FAULT_STATUS.dword(), 0x0537);
        assert_eq!(MM_VM_CONTEXT1_PROTECTION_FAULT_ADDR.dword(), 0x053F);
        assert_eq!(MM_VM_CONTEXT1_PROTECTION_FAULT_DEFAULT_ADDR.dword(), 0x0547);
        assert_eq!(MM_VM_CONTEXT0_PAGE_TABLE_BASE_ADDR.dword(), 0x054F);
        assert_eq!(MM_VM_CONTEXT8_PAGE_TABLE_BASE_ADDR.dword(), 0x050E);
        assert_eq!(MM_IH_RB_CNTL.dword(), 0x0E30);
        assert_eq!(MM_IH_RB_RPTR.dword(), 0x0E32);
        assert_eq!(MM_IH_RB_WPTR.dword(), 0x0E33);
        assert_eq!(MM_SDMA0_GFX_RB_CNTL.dword(), 0x3480);
        assert_eq!(MM_SDMA1_GFX_RB_CNTL.dword(), 0x3680);
        assert_eq!(MM_BIF_FB_EN.dword(), 0x1524);

        assert_eq!(vm_context_pt_base_reg(0), Ok(RegOffset::new(0x054F)));
        assert_eq!(vm_context_pt_base_reg(7), Ok(RegOffset::new(0x0556)));
        assert_eq!(vm_context_pt_base_reg(8), Ok(RegOffset::new(0x050E)));
        assert_eq!(vm_context_pt_base_reg(15), Ok(RegOffset::new(0x0515)));
        assert_eq!(
            vm_context_pt_base_reg(16),
            Err(DriverError::InvalidArgument)
        );

        assert_eq!(
            sdma_engine_reg(0, MM_SDMA0_GFX_RB_WPTR),
            Ok(MM_SDMA0_GFX_RB_WPTR)
        );
        assert_eq!(
            sdma_engine_reg(1, MM_SDMA0_GFX_RB_WPTR),
            Ok(MM_SDMA1_GFX_RB_WPTR)
        );
        assert_eq!(
            sdma_engine_reg(2, MM_SDMA0_GFX_RB_WPTR),
            Err(DriverError::InvalidArgument)
        );
    }

    #[test]
    fn decodes_gmc8_vm_fault_status_exact_bitfields() {
        // Faulting VA page 0x0000_0005_DEAD_0000 -> addr_reg = 0x005D_EAD0
        let addr_reg: u32 = 0x005D_EAD0;
        // vmid=4, protections=0x11 (valid bit0 + write bit4), rw=Write, client_id=0x048 (72), atomic=true
        let status_reg = encode_gmc8_fault_status(4, 0x11, Gmc8FaultAccess::Write, 0x048, true)
            .expect("encode status");
        assert_eq!(status_reg, 0x2904_8011);

        let info = decode_gmc8_fault_status(addr_reg, status_reg);
        assert_eq!(info.fault_va, GpuVa::new(0x0000_0005_DEAD_0000));
        assert_eq!(info.vmid, 4);
        assert_eq!(info.protections, 0x11);
        assert!(info.prot_valid);
        assert!(!info.prot_read);
        assert!(info.prot_write);
        assert!(!info.prot_exec);
        assert_eq!(info.rw, Gmc8FaultAccess::Write);
        assert_eq!(info.memory_client_id, 0x048);
        assert!(info.atomic);
    }

    #[test]
    fn mock_mmio_bus_handles_seed_update_tlb_flush_and_fault_clear() {
        let mut bus = MockMmioBus::<16, 16>::new();
        assert_eq!(bus.read32(MM_GRBM_STATUS), Ok(0));

        bus.seed(
            MM_GRBM_STATUS,
            GRBM_STATUS_GUI_ACTIVE_MASK | GRBM_STATUS_CP_BUSY_MASK,
        )
        .expect("seed grbm");
        assert_eq!(bus.total_writes(), 0);
        assert_ne!(
            bus.read32(MM_GRBM_STATUS).expect("read grbm") & GRBM_STATUS_GUI_ACTIVE_MASK,
            0
        );

        program_vmid_page_table_base(&mut bus, 3, PhysAddr::new(0x0000_0001_0020_0000))
            .expect("program pd base");
        assert_eq!(bus.peek(RegOffset::new(0x0552)), 0x0010_0200);

        bus.seed(MM_VM_INVALIDATE_RESPONSE, 1u32 << 3)
            .expect("seed inv resp");
        let resp = trigger_vm_tlb_invalidate(&mut bus, 1u16 << 3).expect("tlb inv");
        assert_eq!(resp, 1u32 << 3);
        assert_eq!(bus.peek(MM_VM_INVALIDATE_REQUEST), 1u32 << 3);

        // Seed and read/clear a VM fault
        let status =
            encode_gmc8_fault_status(3, 0x28, Gmc8FaultAccess::Read, 0x101, false).expect("status");
        bus.seed(MM_VM_CONTEXT1_PROTECTION_FAULT_ADDR, 0x0001_0000)
            .expect("seed fault addr");
        bus.seed(MM_VM_CONTEXT1_PROTECTION_FAULT_STATUS, status)
            .expect("seed fault status");
        let fault = read_and_clear_gmc8_vm_fault(&mut bus)
            .expect("read fault")
            .expect("must decode fault");
        assert_eq!(fault.vmid, 3);
        assert_eq!(fault.fault_va, GpuVa::new(0x1000_0000));
        assert!(fault.prot_read);
        assert!(fault.prot_exec);
        assert_eq!(fault.rw, Gmc8FaultAccess::Read);
        assert_eq!(fault.memory_client_id, 0x101);
        assert_eq!(bus.peek(MM_VM_CONTEXT1_CNTL2) & 1, 1);
    }
}
