//! Polaris 10 (`gfx803`) circular command ring buffer & doorbell model (`#![no_std]`).
//!
//! Hardware references (`torvalds/linux@693c2e04`):
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_doorbell.h`: `AMDGPU_DOORBELL_ASSIGNMENT`
//!   (`KIQ=0x000`, `MEC_RING0=0x010`, `GFX_RING0=0x020`, `sDMA_ENGINE0=0x1E0`, `sDMA_ENGINE1=0x1E1`)
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_ring.h`: circular `wptr`/`rptr` wrap mask and ring NOP padding
//! - `drivers/gpu/drm/amd/amdgpu/vid.h`: `PACKET3_NOP = 0x10` (`0xFFFF_1000` single-dword NOP)

use amdrive_core::{DriverError, DriverResult};

/// Single-DWORD PM4 Type-3 NOP packet (`header = 0xFFFF_1000` on VI/Polaris CP).
pub const PM4_NOP_DWORD: u32 = 0xFFFF_1000;

/// Single-DWORD SDMA v3.0 NOP packet (`opcode = 0`).
pub const SDMA_NOP_DWORD: u32 = 0x0000_0000;

/// Polaris 10 / VI doorbell QWORD/DWORD slot indices (`amdgpu_doorbell.h`).
pub const AMDGPU_DOORBELL_KIQ: u32 = 0x000;
pub const AMDGPU_DOORBELL_HIQ: u32 = 0x001;
pub const AMDGPU_DOORBELL_MEC_RING0: u32 = 0x010;
pub const AMDGPU_DOORBELL_GFX_RING0: u32 = 0x020;
pub const AMDGPU_DOORBELL_SDMA_ENGINE0: u32 = 0x1E0;
pub const AMDGPU_DOORBELL_SDMA_ENGINE1: u32 = 0x1E1;
pub const AMDGPU_DOORBELL_IH: u32 = 0x1E8;

/// Hardware engine kind for a Polaris 10 ring buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolarisRingKind {
    /// Graphics / Compute primary ring (`GFX_RING0`).
    Gfx,
    /// Compute MEC ring (`MEC_RING0 + index`, `0..8`).
    ComputeMec(u8),
    /// System DMA engine ring (`0` or `1` on Polaris 10).
    Sdma(u8),
}

impl PolarisRingKind {
    /// Returns the verified Polaris 10 doorbell index for this ring.
    pub fn doorbell_index(self) -> DriverResult<u32> {
        match self {
            Self::Gfx => Ok(AMDGPU_DOORBELL_GFX_RING0),
            Self::ComputeMec(idx) if idx < 8 => Ok(AMDGPU_DOORBELL_MEC_RING0 + u32::from(idx)),
            Self::Sdma(0) => Ok(AMDGPU_DOORBELL_SDMA_ENGINE0),
            Self::Sdma(1) => Ok(AMDGPU_DOORBELL_SDMA_ENGINE1),
            _ => Err(DriverError::InvalidArgument),
        }
    }

    /// Returns the NOP DWORD used to pad alignment / wrap boundaries.
    pub const fn nop_dword(self) -> u32 {
        match self {
            Self::Gfx | Self::ComputeMec(_) => PM4_NOP_DWORD,
            Self::Sdma(_) => SDMA_NOP_DWORD,
        }
    }

    /// Minimum alignment (in DWORDs) required at packet commit boundaries.
    pub const fn align_dwords(self) -> u32 {
        match self {
            // Polaris CP/MEC fetch granularity is 8 DWORDs (32 bytes).
            Self::Gfx | Self::ComputeMec(_) => 8,
            // SDMA v3.0 aligns to 8 DWORDs as well.
            Self::Sdma(_) => 8,
        }
    }
}

/// Pure data descriptor of the doorbell register write needed to notify the GPU.
///
/// The `#![no_std]` core never performs raw MMIO writes; the kernel adapter writes
/// `wptr_dwords` to `doorbell_bar_base + doorbell_byte_offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DoorbellCommit {
    /// Logical doorbell index (`AMDGPU_DOORBELL_*`).
    pub doorbell_index: u32,
    /// Byte offset inside the PCIe Doorbell BAR (`doorbell_index * 4` on VI/Polaris 32-bit doorbells).
    pub doorbell_byte_offset: u32,
    /// Masked 32-bit write pointer value (in DWORDs for CP/MEC; in bytes for SDMA v3.0).
    pub wptr_value: u32,
    /// Total DWORDs emitted by this commit (including alignment NOP padding).
    pub dwords_emitted: u32,
}

/// Fixed-storage circular Polaris 10 ring buffer (`CAP` must be a power of two >= 16).
#[derive(Debug)]
pub struct PolarisRing<const CAP: usize> {
    kind: PolarisRingKind,
    doorbell_index: u32,
    buf: [u32; CAP],
    /// Monotonic write pointer (DWORD index; hardware sees `wptr & mask`).
    wptr: u64,
    /// Last observed hardware read pointer (monotonic DWORD index).
    rptr: u64,
}

impl<const CAP: usize> PolarisRing<CAP> {
    /// Creates a zero-initialized Polaris ring after validating power-of-two capacity and doorbell index.
    pub fn new(kind: PolarisRingKind) -> DriverResult<Self> {
        if CAP < 16 || !CAP.is_power_of_two() || CAP > (u32::MAX as usize / 4) {
            return Err(DriverError::InvalidArgument);
        }
        let doorbell_index = kind.doorbell_index()?;
        Ok(Self {
            kind,
            doorbell_index,
            buf: [0u32; CAP],
            wptr: 0,
            rptr: 0,
        })
    }

    pub const fn kind(&self) -> PolarisRingKind {
        self.kind
    }

    pub const fn capacity_dwords(&self) -> usize {
        CAP
    }

    pub const fn ptr_mask(&self) -> u32 {
        (CAP as u32) - 1
    }

    pub const fn wptr_monotonic(&self) -> u64 {
        self.wptr
    }

    pub const fn rptr_monotonic(&self) -> u64 {
        self.rptr
    }

    /// Number of unconsumed DWORDs currently pending in the ring.
    pub const fn used_dwords(&self) -> usize {
        (self.wptr - self.rptr) as usize
    }

    /// Number of free DWORDs available without overtaking `rptr` (keeps 1 alignment slot guard).
    pub const fn free_dwords(&self) -> usize {
        let guard = self.kind.align_dwords() as usize;
        let used = self.used_dwords();
        if used + guard >= CAP {
            0
        } else {
            CAP - used - guard
        }
    }

    /// Advances the cached hardware `rptr` from a hardware read-pointer register snapshot.
    ///
    /// `hw_rptr_dwords` is the masked `[0..CAP)` DWORD position read from `CP_HQD_PQ_RPTR`
    /// or `SDMA_GFX_RB_RPTR >> 2`.
    pub fn update_hw_rptr(&mut self, hw_rptr_dwords: u32) -> DriverResult<()> {
        let masked = hw_rptr_dwords & self.ptr_mask();
        let cur_masked = (self.rptr as u32) & self.ptr_mask();
        let delta = masked.wrapping_sub(cur_masked) & self.ptr_mask();
        let new_rptr = self.rptr + u64::from(delta);
        if new_rptr > self.wptr {
            return Err(DriverError::OutOfBounds);
        }
        self.rptr = new_rptr;
        Ok(())
    }

    /// Pushes a complete command packet slice into the circular ring, pads to the engine's
    /// 8-DWORD fetch alignment using engine-native NOPs, and returns the doorbell commit descriptor.
    pub fn push_packet(&mut self, packet: &[u32]) -> DriverResult<DoorbellCommit> {
        if packet.is_empty() {
            return Err(DriverError::InvalidArgument);
        }
        let align = self.kind.align_dwords() as usize;
        let rem = (self.wptr as usize + packet.len()) % align;
        let pad = if rem == 0 { 0 } else { align - rem };
        let total = packet
            .len()
            .checked_add(pad)
            .ok_or(DriverError::InvalidArgument)?;

        if total > self.free_dwords() {
            return Err(DriverError::OutOfMemory);
        }

        let mask = CAP - 1;
        for &dw in packet {
            let idx = (self.wptr as usize) & mask;
            self.buf[idx] = dw;
            self.wptr += 1;
        }
        let nop = self.kind.nop_dword();
        for _ in 0..pad {
            let idx = (self.wptr as usize) & mask;
            self.buf[idx] = nop;
            self.wptr += 1;
        }

        let masked_dwords = (self.wptr as u32) & self.ptr_mask();
        let wptr_value = match self.kind {
            PolarisRingKind::Gfx | PolarisRingKind::ComputeMec(_) => masked_dwords,
            // SDMA v3.0 (Polaris10) doorbell & RB_WPTR are addressed in bytes (`dwords << 2`).
            PolarisRingKind::Sdma(_) => masked_dwords << 2,
        };

        Ok(DoorbellCommit {
            doorbell_index: self.doorbell_index,
            doorbell_byte_offset: self.doorbell_index * 4,
            wptr_value,
            dwords_emitted: total as u32,
        })
    }

    /// Exposes the raw ring storage for offline inspection or DMA mirror verification.
    pub const fn storage(&self) -> &[u32; CAP] {
        &self.buf
    }

    /// Resets `wptr` and `rptr` to zero (called strictly after hardware engine reset).
    pub fn reset(&mut self) {
        self.buf = [0u32; CAP];
        self.wptr = 0;
        self.rptr = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_ring_wraps_cleanly_and_pads_to_8_dwords() {
        let mut ring = PolarisRing::<32>::new(PolarisRingKind::ComputeMec(0)).expect("create ring");
        assert_eq!(ring.free_dwords(), 24);

        // Emit 5 DWORDs -> padded to 8 DWORDs with PM4_NOP_DWORD
        let c1 = ring.push_packet(&[1, 2, 3, 4, 5]).expect("push 1");
        assert_eq!(c1.doorbell_index, AMDGPU_DOORBELL_MEC_RING0);
        assert_eq!(c1.doorbell_byte_offset, 0x40);
        assert_eq!(c1.dwords_emitted, 8);
        assert_eq!(c1.wptr_value, 8);
        assert_eq!(ring.storage()[5..8], [PM4_NOP_DWORD; 3]);

        // Fill remaining 16 DWORDs
        let c2 = ring.push_packet(&[0xAA; 16]).expect("push 2");
        assert_eq!(c2.wptr_value, 24);
        assert_eq!(ring.free_dwords(), 0);

        // Ring full -> must reject cleanly
        assert_eq!(ring.push_packet(&[0xBB; 4]), Err(DriverError::OutOfMemory));

        // Hardware completes first 16 DWORDs -> rptr advances to 16, freeing 16 DWORDs across wrap!
        ring.update_hw_rptr(16).expect("advance rptr");
        assert_eq!(ring.free_dwords(), 16);

        // Wrap around index 32 -> 0..8
        let c3 = ring.push_packet(&[0xCC; 12]).expect("push wrap");
        assert_eq!(c3.dwords_emitted, 16);
        assert_eq!(c3.wptr_value, 8); // (24 + 16) & 31 == 8
        assert_eq!(ring.storage()[24..32], [0xCC; 8]);
        assert_eq!(ring.storage()[0..4], [0xCC; 4]);
        assert_eq!(ring.storage()[4..8], [PM4_NOP_DWORD; 4]);
    }

    #[test]
    fn sdma_ring_reports_byte_wptr_and_validates_engine_index() {
        let mut sdma = PolarisRing::<32>::new(PolarisRingKind::Sdma(1)).expect("sdma1");
        let commit = sdma.push_packet(&[1, 2, 3]).expect("push");
        assert_eq!(commit.doorbell_index, AMDGPU_DOORBELL_SDMA_ENGINE1);
        assert_eq!(commit.dwords_emitted, 8);
        assert_eq!(commit.wptr_value, 8 * 4); // SDMA v3.0 byte offset
        assert_eq!(sdma.storage()[3..8], [SDMA_NOP_DWORD; 5]);

        assert_eq!(
            PolarisRing::<32>::new(PolarisRingKind::Sdma(2)).err(),
            Some(DriverError::InvalidArgument)
        );
        assert_eq!(
            PolarisRing::<24>::new(PolarisRingKind::Gfx).err(),
            Some(DriverError::InvalidArgument)
        );
    }
}
