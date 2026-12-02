//! Polaris 10 / Volcanic Islands IH v3.0 Interrupt Vector (IV) ring decoder (`#![no_std]`).
//!
//! Hardware references (`torvalds/linux@693c2e04`):
//! - `drivers/gpu/drm/amd/amdgpu/tonga_ih.c`: `tonga_ih_decode_iv()` (16-byte / 4-DWORD IV format)
//! - `drivers/gpu/drm/amd/include/ivsrcid/ivsrcid_vislands30.h`:
//!   - `VISLANDS30_IV_SRCID_SYS_MEM_PROT_FAULT = 141` (`0x8d`)
//!   - `VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT = 146` (`0x92`)
//!   - `VISLANDS30_IV_SRCID_GFX_MEM_PROT_FAULT = 147` (`0x93`)
//!   - `VISLANDS30_IV_SRCID_CP_EOP = 181` (`0xb5`)
//!   - `VISLANDS30_IV_SRCID_SDMA_TRAP = 224` (`0xe0`)

use amdrive_core::{DriverError, DriverResult};

/// Size of a single Polaris 10 / Tonga IH v3.0 Interrupt Vector ring entry in bytes.
pub const VI_IH_IV_ENTRY_BYTES: usize = 16;
/// Size of a single IH v3.0 IV entry in 32-bit DWORDs.
pub const VI_IH_IV_ENTRY_DWORDS: usize = 4;

/// Verified Volcanic Islands / Polaris 10 hardware interrupt source IDs (`ivsrcid_vislands30.h`).
pub const VISLANDS30_IV_SRCID_SYS_MEM_PROT_FAULT: u8 = 141;
pub const VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT: u8 = 146;
pub const VISLANDS30_IV_SRCID_GFX_MEM_PROT_FAULT: u8 = 147;
pub const VISLANDS30_IV_SRCID_CP_EOP: u8 = 181;
pub const VISLANDS30_IV_SRCID_SDMA_TRAP: u8 = 224;

/// Semantic classification of a decoded Polaris 10 interrupt source ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolarisIrqSource {
    /// Command Processor End-of-Pipe fence completion (`src_id = 181`).
    CpEop,
    /// SDMA trap / fence completion (`src_id = 224`).
    SdmaTrap,
    /// System memory protection fault (`src_id = 141`).
    SysMemProtFault,
    /// Graphics / Compute GPUVM invalid page fault (`src_id = 146`).
    GfxPageInvalidFault,
    /// Graphics / Compute GPUVM memory protection fault (`src_id = 147`).
    GfxMemProtFault,
    /// Unclassified / auxiliary VI interrupt source.
    Other(u8),
}

impl PolarisIrqSource {
    pub const fn from_src_id(src_id: u8) -> Self {
        match src_id {
            VISLANDS30_IV_SRCID_CP_EOP => Self::CpEop,
            VISLANDS30_IV_SRCID_SDMA_TRAP => Self::SdmaTrap,
            VISLANDS30_IV_SRCID_SYS_MEM_PROT_FAULT => Self::SysMemProtFault,
            VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT => Self::GfxPageInvalidFault,
            VISLANDS30_IV_SRCID_GFX_MEM_PROT_FAULT => Self::GfxMemProtFault,
            other => Self::Other(other),
        }
    }

    /// Returns `true` if this interrupt indicates a GPUVM fault requiring recovery.
    pub const fn is_vm_fault(self) -> bool {
        matches!(
            self,
            Self::SysMemProtFault | Self::GfxPageInvalidFault | Self::GfxMemProtFault
        )
    }

    /// Returns `true` if this interrupt signals compute/SDMA fence completion.
    pub const fn is_fence_completion(self) -> bool {
        matches!(self, Self::CpEop | Self::SdmaTrap)
    }
}

/// Decoded Polaris 10 / Tonga IH v3.0 interrupt vector entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolarisIvEntry {
    pub src_id: u8,
    pub source: PolarisIrqSource,
    /// 28-bit `src_data[0]` field (`dw[1] & 0x0FFF_FFFF`).
    pub src_data: u32,
    pub ring_id: u8,
    pub vmid: u8,
    pub pasid: u16,
    /// Raw 4th DWORD (timestamp / auxiliary metadata on VI IH v3.0).
    pub raw_dw3: u32,
}

/// Decodes a single 4-DWORD (16-byte) little-endian Polaris 10 IH v3.0 IV entry.
///
/// Matches `tonga_ih_decode_iv()` bit-for-bit:
/// - `src_id = dw[0] & 0xff`
/// - `src_data = dw[1] & 0x0fff_ffff`
/// - `ring_id = dw[2] & 0xff`
/// - `vmid = (dw[2] >> 8) & 0xff`
/// - `pasid = (dw[2] >> 16) & 0xffff`
#[inline]
pub const fn decode_vi_ih_iv(dw: [u32; 4]) -> PolarisIvEntry {
    let src_id = (dw[0] & 0xFF) as u8;
    let src_data = dw[1] & 0x0FFF_FFFF;
    let ring_id = (dw[2] & 0xFF) as u8;
    let vmid = ((dw[2] >> 8) & 0xFF) as u8;
    let pasid = ((dw[2] >> 16) & 0xFFFF) as u16;
    PolarisIvEntry {
        src_id,
        source: PolarisIrqSource::from_src_id(src_id),
        src_data,
        ring_id,
        vmid,
        pasid,
        raw_dw3: dw[3],
    }
}

/// Stateful Polaris 10 IH v3.0 circular ring consumer (`rptr` / `wptr` in bytes, matching `tonga_ih.c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IhRingCursor {
    ring_bytes: u32,
    ptr_mask: u32,
    rptr_bytes: u32,
}

impl IhRingCursor {
    /// Creates a cursor for an IH ring whose byte size is a power of two >= 64.
    pub fn new(ring_bytes: u32) -> DriverResult<Self> {
        if ring_bytes < 64 || !ring_bytes.is_power_of_two() {
            return Err(DriverError::InvalidArgument);
        }
        Ok(Self {
            ring_bytes,
            ptr_mask: ring_bytes - 1,
            rptr_bytes: 0,
        })
    }

    pub const fn rptr_bytes(&self) -> u32 {
        self.rptr_bytes
    }

    pub const fn ring_bytes(&self) -> u32 {
        self.ring_bytes
    }

    /// Decodes the next available IV entry if `rptr_bytes != (wptr_bytes & ptr_mask)`,
    /// advancing `rptr_bytes` by `16` bytes with wrap-around.
    pub fn pop_next(
        &mut self,
        ring_dwords: &[u32],
        wptr_bytes: u32,
    ) -> DriverResult<Option<PolarisIvEntry>> {
        if ring_dwords.len() * 4 < self.ring_bytes as usize {
            return Err(DriverError::InvalidArgument);
        }
        if (wptr_bytes & 0xF) != 0 {
            return Err(DriverError::InvalidArgument);
        }
        let target = wptr_bytes & self.ptr_mask;
        if self.rptr_bytes == target {
            return Ok(None);
        }
        let idx = (self.rptr_bytes >> 2) as usize;
        let dw = [
            ring_dwords[idx],
            ring_dwords[idx + 1],
            ring_dwords[idx + 2],
            ring_dwords[idx + 3],
        ];
        self.rptr_bytes = (self.rptr_bytes + VI_IH_IV_ENTRY_BYTES as u32) & self.ptr_mask;
        Ok(Some(decode_vi_ih_iv(dw)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_cp_eop_and_vm_fault_interrupt_vectors_exact_bitfields() {
        // CP_EOP (src_id=181), src_data=0x1234567, ring_id=0x03, vmid=0x02, pasid=0x8001
        let eop_dw = [
            u32::from(VISLANDS30_IV_SRCID_CP_EOP),
            0xF123_4567, // upper 4 bits must be masked off (& 0x0FFF_FFFF)
            (0x8001u32 << 16) | (0x02u32 << 8) | 0x03u32,
            0xDEAD_BEEF,
        ];
        let eop = decode_vi_ih_iv(eop_dw);
        assert_eq!(eop.src_id, 181);
        assert_eq!(eop.source, PolarisIrqSource::CpEop);
        assert!(eop.source.is_fence_completion());
        assert!(!eop.source.is_vm_fault());
        assert_eq!(eop.src_data, 0x0123_4567);
        assert_eq!(eop.ring_id, 3);
        assert_eq!(eop.vmid, 2);
        assert_eq!(eop.pasid, 0x8001);

        // GFX_PAGE_INV_FAULT (src_id=146)
        let fault_dw = [
            u32::from(VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT),
            0x0000_0040,
            (0x0007u32 << 16) | (0x05u32 << 8) | 0x01u32,
            0,
        ];
        let fault = decode_vi_ih_iv(fault_dw);
        assert_eq!(fault.source, PolarisIrqSource::GfxPageInvalidFault);
        assert!(fault.source.is_vm_fault());
        assert_eq!(fault.vmid, 5);
        assert_eq!(fault.pasid, 7);
    }

    #[test]
    fn ih_ring_cursor_pops_and_wraps_byte_rptr() {
        let mut ring = [0u32; 16]; // 64 bytes = 4 entries
        // Entry 3 (byte offset 48 -> dword 12..16): SDMA_TRAP
        ring[12] = u32::from(VISLANDS30_IV_SRCID_SDMA_TRAP);
        ring[13] = 0x42;
        ring[14] = (0x0009u32 << 16) | (0x01u32 << 8) | 0x04u32;
        // Entry 0 (byte offset 0 -> dword 0..4): GFX_MEM_PROT_FAULT
        ring[0] = u32::from(VISLANDS30_IV_SRCID_GFX_MEM_PROT_FAULT);
        ring[1] = 0x77;
        ring[2] = (0x000Au32 << 16) | (0x03u32 << 8) | 0x02u32;

        let mut cursor = IhRingCursor::new(64).expect("cursor");
        // Advance to offset 48 via 3 dummy entries at wptr=48, then wrap to wptr=16
        assert_eq!(cursor.pop_next(&ring, 0).expect("empty"), None);
        let e0 = cursor.pop_next(&ring, 16).expect("pop0").expect("some");
        assert_eq!(e0.source, PolarisIrqSource::GfxMemProtFault);
        assert_eq!(cursor.rptr_bytes(), 16);

        // Drain to 48 then wrap around 64 -> 0
        let _ = cursor.pop_next(&ring, 48).expect("pop1");
        let _ = cursor.pop_next(&ring, 48).expect("pop2");
        assert_eq!(cursor.rptr_bytes(), 48);
        let e3 = cursor.pop_next(&ring, 0).expect("wrap pop3").expect("some");
        assert_eq!(e3.source, PolarisIrqSource::SdmaTrap);
        assert_eq!(e3.src_data, 0x42);
        assert_eq!(cursor.rptr_bytes(), 0);
    }
}
