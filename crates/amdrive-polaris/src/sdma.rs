//! Polaris 10 (`gfx803`) SDMA v3.0 / v3.1 packet builder and offline conformance
//! validator (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Every opcode, sub-opcode, word layout, and count encoding is verified directly
//! against `torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790`:
//! - `drivers/gpu/drm/amd/amdgpu/tonga_sdma_pkt_open.h`
//! - `drivers/gpu/drm/amd/amdgpu/sdma_v3_0.c`
//!
//! **CRITICAL SDMA v3.0 vs v4.0 ENCODING FACT (Verified in `sdma_v3_0.c`):**
//! On Volcanic Islands / Polaris 10 (SDMA v3.0 / v3.1), `SDMA_OP_COPY` linear copy
//! (`sdma_v3_0.c:921, 1552`), `SDMA_OP_CONST_FILL` (`sdma_v3_0.c:1579`), and
//! `SDMA_OP_WRITE` linear write (`sdma_v3_0.c:871, 950`) encode the **exact byte/DWORD
//! count directly** (NOT `count - 1`, which was only introduced on Vega10 / SDMA v4.0+).
//! The maximum byte count per single `COPY_LINEAR` or `CONST_FILL` packet is
//! `0x003F_FFE0` (`sdma_v3_0.c:1583, 1587`: `/* not 0x3fffff due to HW limitation */`).
//! By contrast, `SDMA_OP_NOP` burst padding (`bits [29:16]`) encodes `extra_dwords =
//! total_dwords - 1` (`sdma_v3_0.c:407-408, 1006`).

use amdrive_core::{DriverError, DriverResult, GpuVa};

use crate::ring::{DoorbellCommit, PolarisRing, PolarisRingKind};
use crate::vm::POLARIS_MAX_VA_BITS;

/// Verified SDMA v3.0 opcodes (`tonga_sdma_pkt_open.h:26-40`).
pub const SDMA_OP_NOP: u8 = 0;
pub const SDMA_OP_COPY: u8 = 1;
pub const SDMA_OP_WRITE: u8 = 2;
pub const SDMA_OP_INDIRECT: u8 = 4;
pub const SDMA_OP_FENCE: u8 = 5;
pub const SDMA_OP_TRAP: u8 = 6;
pub const SDMA_OP_SEM: u8 = 7;
pub const SDMA_OP_POLL_REGMEM: u8 = 8;
pub const SDMA_OP_COND_EXE: u8 = 9;
pub const SDMA_OP_ATOMIC: u8 = 10;
pub const SDMA_OP_CONST_FILL: u8 = 11;
pub const SDMA_OP_GEN_PTEPDE: u8 = 12;
pub const SDMA_OP_TIMESTAMP: u8 = 13;
pub const SDMA_OP_SRBM_WRITE: u8 = 14;
pub const SDMA_OP_PRE_EXE: u8 = 15;

/// Verified SDMA v3.0 linear sub-opcodes (`tonga_sdma_pkt_open.h:44, 50`).
pub const SDMA_SUBOP_COPY_LINEAR: u8 = 0;
pub const SDMA_SUBOP_WRITE_LINEAR: u8 = 0;

/// Maximum byte count per SDMA v3.0 linear copy packet (`sdma_v3_0.c:1583`).
pub const SDMA_V3_COPY_MAX_BYTES: u32 = 0x003F_FFE0;
/// Maximum byte count per SDMA v3.0 constant fill packet (`sdma_v3_0.c:1587`).
pub const SDMA_V3_FILL_MAX_BYTES: u32 = 0x003F_FFE0;
/// 22-bit hardware count field mask (`tonga_sdma_pkt_open.h:91, 1384, 1946`).
pub const SDMA_V3_COUNT_MASK: u32 = 0x003F_FFFF;
/// 28-bit hardware `SDMA_OP_TRAP` interrupt context mask (`tonga_sdma_pkt_open.h:2217`).
pub const SDMA_V3_TRAP_INT_CTX_MASK: u32 = 0x0FFF_FFFF;
/// 20-bit hardware `SDMA_OP_INDIRECT` IB size mask (`tonga_sdma_pkt_open.h:1670`).
pub const SDMA_V3_INDIRECT_SIZE_MASK: u32 = 0x000F_FFFF;
/// 14-bit burst NOP count field mask (`tonga_sdma_pkt_open.h:2241`).
pub const SDMA_V3_NOP_COUNT_MASK: u32 = 0x0000_3FFF;
/// Required SDMA v3.0 IB length alignment in DWORDs (`32` bytes = `8` DWORDs, `sdma_v3_0.c:1001`).
pub const SDMA_V3_IB_ALIGN_DWORDS: usize = 8;

/// Encodes an SDMA v3.0 packet header word (`op` in `[7:0]`, `sub_op` in `[15:8]`).
#[inline]
pub const fn sdma_pkt_header(op: u8, sub_op: u8) -> u32 {
    (op as u32) | ((sub_op as u32) << 8)
}

#[inline]
fn validate_polaris_va_span(va: GpuVa, byte_len: u64, align: u64) -> DriverResult<()> {
    if va.is_null() || byte_len == 0 {
        return Err(DriverError::InvalidArgument);
    }
    if align > 1 && !va.is_aligned(align) {
        return Err(DriverError::InvalidAlignment);
    }
    let end = va
        .checked_add(byte_len)
        .ok_or(DriverError::AddressOverflow)?;
    if end.raw() > (1u64 << POLARIS_MAX_VA_BITS) {
        return Err(DriverError::OutOfBounds);
    }
    Ok(())
}

/// Fixed-capacity `#![no_std]` SDMA v3.0 Indirect Buffer / ring packet builder.
#[derive(Debug)]
pub struct SdmaV3Builder<'a> {
    buf: &'a mut [u32],
    len: usize,
}

impl<'a> SdmaV3Builder<'a> {
    pub fn new(buf: &'a mut [u32]) -> Self {
        Self { buf, len: 0 }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_dwords(&self) -> &[u32] {
        &self.buf[..self.len]
    }

    fn push(&mut self, word: u32) -> DriverResult<()> {
        if self.len >= self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        self.buf[self.len] = word;
        self.len += 1;
        Ok(())
    }

    /// Emits a single 1-DWORD `SDMA_OP_NOP` (`0x0000_0000`).
    pub fn emit_nop(&mut self) -> DriverResult<()> {
        self.push(sdma_pkt_header(SDMA_OP_NOP, 0))
    }

    /// Emits a burst `SDMA_OP_NOP` spanning `total_dwords` (`1..=16384`) DWORDs,
    /// matching `sdma_v3_0_ring_insert_nop()` (`sdma_v3_0.c:406-411`).
    pub fn emit_burst_nop(&mut self, total_dwords: usize) -> DriverResult<()> {
        if total_dwords == 0 || total_dwords > (SDMA_V3_NOP_COUNT_MASK as usize + 1) {
            return Err(DriverError::InvalidArgument);
        }
        if self.len + total_dwords > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        let extra = (total_dwords - 1) as u32;
        self.push(sdma_pkt_header(SDMA_OP_NOP, 0) | (extra << 16))?;
        for _ in 0..extra {
            self.push(0)?;
        }
        Ok(())
    }

    /// Pads the IB length up to a multiple of `align_dwords` (typically `8` DWORDs = 32 bytes,
    /// matching `sdma_v3_0_ring_pad_ib()` at `sdma_v3_0.c:994-1010`).
    pub fn pad_to_dwords(&mut self, align_dwords: usize, burst_nop: bool) -> DriverResult<()> {
        if !align_dwords.is_power_of_two() {
            return Err(DriverError::InvalidAlignment);
        }
        let rem = self.len & (align_dwords - 1);
        if rem == 0 {
            return Ok(());
        }
        let pad = align_dwords - rem;
        if self.len + pad > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        if burst_nop {
            self.emit_burst_nop(pad)
        } else {
            for _ in 0..pad {
                self.emit_nop()?;
            }
            Ok(())
        }
    }

    /// Emits a 7-DWORD `SDMA_OP_COPY` linear copy packet (`SDMA_SUBOP_COPY_LINEAR = 0`),
    /// matching `sdma_v3_0_emit_copy_buffer()` (`sdma_v3_0.c:1544-1558`).
    ///
    /// Uses raw `byte_count` (`1..=0x3fffe0`) per SDMA v3.0 hardware encoding.
    pub fn emit_copy_linear(
        &mut self,
        src_va: GpuVa,
        dst_va: GpuVa,
        byte_count: u32,
    ) -> DriverResult<()> {
        if byte_count == 0 || byte_count > SDMA_V3_COPY_MAX_BYTES {
            return Err(DriverError::InvalidArgument);
        }
        validate_polaris_va_span(src_va, u64::from(byte_count), 1)?;
        validate_polaris_va_span(dst_va, u64::from(byte_count), 1)?;
        if self.len + 7 > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        let src = src_va.raw();
        let dst = dst_va.raw();
        self.push(sdma_pkt_header(SDMA_OP_COPY, SDMA_SUBOP_COPY_LINEAR))?;
        self.push(byte_count)?;
        self.push(0)?; // DW2: src/dst endian swap = 0
        self.push(src as u32)?;
        self.push((src >> 32) as u32)?;
        self.push(dst as u32)?;
        self.push((dst >> 32) as u32)?;
        Ok(())
    }

    /// Emits a `(4 + data.len())`-DWORD `SDMA_OP_WRITE` linear write packet
    /// (`SDMA_SUBOP_WRITE_LINEAR = 0`), matching `sdma_v3_0_ring_test_ib()` and
    /// `sdma_v3_0_vm_write_pte()` (`sdma_v3_0.c:867-872, 940-956`).
    pub fn emit_write_linear(&mut self, dst_va: GpuVa, data: &[u32]) -> DriverResult<()> {
        if data.is_empty() || data.len() > (SDMA_V3_COUNT_MASK as usize) {
            return Err(DriverError::InvalidArgument);
        }
        let byte_len = (data.len() as u64)
            .checked_mul(4)
            .ok_or(DriverError::AddressOverflow)?;
        validate_polaris_va_span(dst_va, byte_len, 4)?;
        let total = 4usize
            .checked_add(data.len())
            .ok_or(DriverError::InvalidArgument)?;
        if self.len + total > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        let dst = dst_va.raw();
        self.push(sdma_pkt_header(SDMA_OP_WRITE, SDMA_SUBOP_WRITE_LINEAR))?;
        self.push(dst as u32)?;
        self.push((dst >> 32) as u32)?;
        self.push(data.len() as u32)?;
        for &dw in data {
            self.push(dw)?;
        }
        Ok(())
    }

    /// Emits a 4-DWORD `SDMA_OP_FENCE` packet (`sdma_v3_0.c:496-499`).
    pub fn emit_fence(&mut self, fence_va: GpuVa, seq: u32) -> DriverResult<()> {
        validate_polaris_va_span(fence_va, 4, 4)?;
        if self.len + 4 > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        let addr = fence_va.raw();
        self.push(sdma_pkt_header(SDMA_OP_FENCE, 0))?;
        self.push(addr as u32)?;
        self.push((addr >> 32) as u32)?;
        self.push(seq)?;
        Ok(())
    }

    /// Emits a 2-DWORD `SDMA_OP_TRAP` packet (`sdma_v3_0.c:515-516`), raising
    /// `VISLANDS30_IV_SRCID_SDMA_TRAP (224)` with 28-bit `int_context` in IH `src_data`.
    pub fn emit_trap(&mut self, int_context: u32) -> DriverResult<()> {
        if int_context > SDMA_V3_TRAP_INT_CTX_MASK {
            return Err(DriverError::InvalidArgument);
        }
        if self.len + 2 > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        self.push(sdma_pkt_header(SDMA_OP_TRAP, 0))?;
        self.push(int_context)?;
        Ok(())
    }

    /// Emits a 5-DWORD `SDMA_OP_CONST_FILL` packet (`sdma_v3_0.c:1570-1580`).
    ///
    /// `dst_va` and `byte_count` must be 4-byte aligned, with `1 <= byte_count <= 0x3fffe0`.
    pub fn emit_const_fill(
        &mut self,
        dst_va: GpuVa,
        pattern: u32,
        byte_count: u32,
    ) -> DriverResult<()> {
        if byte_count == 0 || byte_count > SDMA_V3_FILL_MAX_BYTES || (byte_count & 3) != 0 {
            return Err(DriverError::InvalidArgument);
        }
        validate_polaris_va_span(dst_va, u64::from(byte_count), 4)?;
        if self.len + 5 > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        let dst = dst_va.raw();
        self.push(sdma_pkt_header(SDMA_OP_CONST_FILL, 0))?;
        self.push(dst as u32)?;
        self.push((dst >> 32) as u32)?;
        self.push(pattern)?;
        self.push(byte_count)?;
        Ok(())
    }

    /// Emits a 6-DWORD `SDMA_OP_INDIRECT` IB jump packet (`sdma_v3_0.c:434-441`).
    ///
    /// Enforces 32-byte IB base alignment (`ib_va & 0x1F == 0`), 8-DWORD IB size
    /// alignment, and 4-bit `vmid` (`0..=15`).
    pub fn emit_indirect(&mut self, vmid: u8, ib_va: GpuVa, ib_dwords: u32) -> DriverResult<()> {
        if vmid >= 16
            || ib_dwords == 0
            || ib_dwords > SDMA_V3_INDIRECT_SIZE_MASK
            || (ib_dwords & 7) != 0
        {
            return Err(DriverError::InvalidArgument);
        }
        let byte_len = u64::from(ib_dwords) * 4;
        validate_polaris_va_span(ib_va, byte_len, 32)?;
        if self.len + 6 > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        let addr = ib_va.raw();
        self.push(sdma_pkt_header(SDMA_OP_INDIRECT, 0) | (u32::from(vmid) << 16))?;
        self.push((addr as u32) & 0xFFFF_FFE0)?;
        self.push((addr >> 32) as u32)?;
        self.push(ib_dwords)?;
        self.push(0)?; // CSA_ADDR_LO
        self.push(0)?; // CSA_ADDR_HI
        Ok(())
    }
}

// ============================================================================
// Offline SDMA v3.0 IB Conformance Validator
// ============================================================================

/// Structural or hardware-invariant failure detected in an SDMA v3.0 IB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdmaValidationError {
    EmptyIb,
    UnalignedIbLength {
        dwords: usize,
        required_align_dwords: usize,
    },
    UnsupportedOpcode {
        offset: usize,
        opcode: u8,
        sub_op: u8,
    },
    TruncatedPacket {
        offset: usize,
        opcode: u8,
        needed_dwords: usize,
        remaining_dwords: usize,
    },
    ReservedBitsNonZero {
        offset: usize,
        opcode: u8,
        word: u32,
    },
    InvalidByteCount {
        offset: usize,
        opcode: u8,
        count: u32,
    },
    InvalidDwordCount {
        offset: usize,
        opcode: u8,
        count: u32,
    },
    InvalidAddress {
        offset: usize,
        opcode: u8,
        va: u64,
    },
    UnalignedAddress {
        offset: usize,
        opcode: u8,
        va: u64,
        required_align: u64,
    },
    AddressOutOfRange {
        offset: usize,
        opcode: u8,
        va: u64,
        len: u64,
    },
    InvalidTrapContext {
        offset: usize,
        raw: u32,
    },
}

/// Summary of a validated Polaris 10 SDMA v3.0 Indirect Buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedSdmaV3Ib {
    pub total_dwords: usize,
    pub packet_count: usize,
    pub nop_dwords: usize,
    pub copy_count: usize,
    pub total_copy_bytes: u64,
    pub write_count: usize,
    pub total_write_dwords: u64,
    pub const_fill_count: usize,
    pub total_fill_bytes: u64,
    pub fence_count: usize,
    pub last_fence_seq: Option<u32>,
    pub trap_count: usize,
    pub indirect_count: usize,
}

fn check_sdma_va(
    offset: usize,
    opcode: u8,
    lo: u32,
    hi: u32,
    byte_len: u64,
    required_align: u64,
) -> Result<GpuVa, SdmaValidationError> {
    let raw = ((hi as u64) << 32) | (lo as u64);
    let va = GpuVa::new(raw);
    if va.is_null() {
        return Err(SdmaValidationError::InvalidAddress {
            offset,
            opcode,
            va: raw,
        });
    }
    if required_align > 1 && !va.is_aligned(required_align) {
        return Err(SdmaValidationError::UnalignedAddress {
            offset,
            opcode,
            va: raw,
            required_align,
        });
    }
    let Some(end) = va.checked_add(byte_len) else {
        return Err(SdmaValidationError::AddressOutOfRange {
            offset,
            opcode,
            va: raw,
            len: byte_len,
        });
    };
    if end.raw() > (1u64 << POLARIS_MAX_VA_BITS) {
        return Err(SdmaValidationError::AddressOutOfRange {
            offset,
            opcode,
            va: raw,
            len: byte_len,
        });
    }
    Ok(va)
}

/// Parses and validates a Polaris 10 SDMA v3.0 Indirect Buffer word-by-word.
///
/// Enforces 8-DWORD (`32`-byte) IB alignment, exact SDMA v3.0 packet lengths,
/// non-zero / bounded copy & fill sizes (`<= 0x3fffe0`), 40-bit Polaris VA range,
/// and alignment invariants.
pub fn validate_sdma_v3_ib(words: &[u32]) -> Result<DecodedSdmaV3Ib, SdmaValidationError> {
    if words.is_empty() {
        return Err(SdmaValidationError::EmptyIb);
    }
    if !words.len().is_multiple_of(SDMA_V3_IB_ALIGN_DWORDS) {
        return Err(SdmaValidationError::UnalignedIbLength {
            dwords: words.len(),
            required_align_dwords: SDMA_V3_IB_ALIGN_DWORDS,
        });
    }

    let mut idx = 0usize;
    let mut packet_count = 0usize;
    let mut nop_dwords = 0usize;
    let mut copy_count = 0usize;
    let mut total_copy_bytes = 0u64;
    let mut write_count = 0usize;
    let mut total_write_dwords = 0u64;
    let mut const_fill_count = 0usize;
    let mut total_fill_bytes = 0u64;
    let mut fence_count = 0usize;
    let mut last_fence_seq = None;
    let mut trap_count = 0usize;
    let mut indirect_count = 0usize;

    while idx < words.len() {
        let hdr = words[idx];
        let opcode = (hdr & 0xFF) as u8;
        let sub_op = ((hdr >> 8) & 0xFF) as u8;
        let remaining = words.len() - idx;

        match opcode {
            SDMA_OP_NOP => {
                if sub_op != 0 || (hdr & 0xC000_0000) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx,
                        opcode,
                        word: hdr,
                    });
                }
                let extra = ((hdr >> 16) & SDMA_V3_NOP_COUNT_MASK) as usize;
                let total_len = 1 + extra;
                if total_len > remaining {
                    return Err(SdmaValidationError::TruncatedPacket {
                        offset: idx,
                        opcode,
                        needed_dwords: total_len,
                        remaining_dwords: remaining,
                    });
                }
                nop_dwords += total_len;
                packet_count += 1;
                idx += total_len;
            }
            SDMA_OP_COPY => {
                if sub_op != SDMA_SUBOP_COPY_LINEAR {
                    return Err(SdmaValidationError::UnsupportedOpcode {
                        offset: idx,
                        opcode,
                        sub_op,
                    });
                }
                // Only bit 27 (`broadcast`) is defined in COPY_LINEAR header upper 16 bits.
                if (hdr & 0xF7FF_0000) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx,
                        opcode,
                        word: hdr,
                    });
                }
                if remaining < 7 {
                    return Err(SdmaValidationError::TruncatedPacket {
                        offset: idx,
                        opcode,
                        needed_dwords: 7,
                        remaining_dwords: remaining,
                    });
                }
                let count_word = words[idx + 1];
                if (count_word & !SDMA_V3_COUNT_MASK) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx + 1,
                        opcode,
                        word: count_word,
                    });
                }
                let byte_count = count_word & SDMA_V3_COUNT_MASK;
                if byte_count == 0 || byte_count > SDMA_V3_COPY_MAX_BYTES {
                    return Err(SdmaValidationError::InvalidByteCount {
                        offset: idx,
                        opcode,
                        count: byte_count,
                    });
                }
                check_sdma_va(
                    idx,
                    opcode,
                    words[idx + 3],
                    words[idx + 4],
                    u64::from(byte_count),
                    1,
                )?;
                check_sdma_va(
                    idx,
                    opcode,
                    words[idx + 5],
                    words[idx + 6],
                    u64::from(byte_count),
                    1,
                )?;
                copy_count += 1;
                total_copy_bytes = total_copy_bytes.saturating_add(u64::from(byte_count));
                packet_count += 1;
                idx += 7;
            }
            SDMA_OP_WRITE => {
                if sub_op != SDMA_SUBOP_WRITE_LINEAR {
                    return Err(SdmaValidationError::UnsupportedOpcode {
                        offset: idx,
                        opcode,
                        sub_op,
                    });
                }
                if (hdr & 0xFFFF_0000) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx,
                        opcode,
                        word: hdr,
                    });
                }
                if remaining < 4 {
                    return Err(SdmaValidationError::TruncatedPacket {
                        offset: idx,
                        opcode,
                        needed_dwords: 4,
                        remaining_dwords: remaining,
                    });
                }
                let dw3 = words[idx + 3];
                // Bits [25:24] are `sw` (endian swap); other bits outside [21:0] are reserved.
                if (dw3 & !(SDMA_V3_COUNT_MASK | (0x3 << 24))) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx + 3,
                        opcode,
                        word: dw3,
                    });
                }
                let dw_count = dw3 & SDMA_V3_COUNT_MASK;
                if dw_count == 0 {
                    return Err(SdmaValidationError::InvalidDwordCount {
                        offset: idx,
                        opcode,
                        count: 0,
                    });
                }
                let total_len = 4 + (dw_count as usize);
                if total_len > remaining {
                    return Err(SdmaValidationError::TruncatedPacket {
                        offset: idx,
                        opcode,
                        needed_dwords: total_len,
                        remaining_dwords: remaining,
                    });
                }
                check_sdma_va(
                    idx,
                    opcode,
                    words[idx + 1],
                    words[idx + 2],
                    u64::from(dw_count) * 4,
                    4,
                )?;
                write_count += 1;
                total_write_dwords = total_write_dwords.saturating_add(u64::from(dw_count));
                packet_count += 1;
                idx += total_len;
            }
            SDMA_OP_INDIRECT => {
                if sub_op != 0 || (hdr & 0xFFF0_0000) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx,
                        opcode,
                        word: hdr,
                    });
                }
                if remaining < 6 {
                    return Err(SdmaValidationError::TruncatedPacket {
                        offset: idx,
                        opcode,
                        needed_dwords: 6,
                        remaining_dwords: remaining,
                    });
                }
                let size_word = words[idx + 3];
                if (size_word & !SDMA_V3_INDIRECT_SIZE_MASK) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx + 3,
                        opcode,
                        word: size_word,
                    });
                }
                let ib_dwords = size_word & SDMA_V3_INDIRECT_SIZE_MASK;
                if ib_dwords == 0 || (ib_dwords & 7) != 0 {
                    return Err(SdmaValidationError::InvalidDwordCount {
                        offset: idx,
                        opcode,
                        count: ib_dwords,
                    });
                }
                check_sdma_va(
                    idx,
                    opcode,
                    words[idx + 1],
                    words[idx + 2],
                    u64::from(ib_dwords) * 4,
                    32,
                )?;
                indirect_count += 1;
                packet_count += 1;
                idx += 6;
            }
            SDMA_OP_FENCE => {
                if sub_op != 0 || (hdr & 0xFFFF_0000) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx,
                        opcode,
                        word: hdr,
                    });
                }
                if remaining < 4 {
                    return Err(SdmaValidationError::TruncatedPacket {
                        offset: idx,
                        opcode,
                        needed_dwords: 4,
                        remaining_dwords: remaining,
                    });
                }
                check_sdma_va(idx, opcode, words[idx + 1], words[idx + 2], 4, 4)?;
                fence_count += 1;
                last_fence_seq = Some(words[idx + 3]);
                packet_count += 1;
                idx += 4;
            }
            SDMA_OP_TRAP => {
                if sub_op != 0 || (hdr & 0xFFFF_0000) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx,
                        opcode,
                        word: hdr,
                    });
                }
                if remaining < 2 {
                    return Err(SdmaValidationError::TruncatedPacket {
                        offset: idx,
                        opcode,
                        needed_dwords: 2,
                        remaining_dwords: remaining,
                    });
                }
                let ctx_word = words[idx + 1];
                if (ctx_word & !SDMA_V3_TRAP_INT_CTX_MASK) != 0 {
                    return Err(SdmaValidationError::InvalidTrapContext {
                        offset: idx + 1,
                        raw: ctx_word,
                    });
                }
                trap_count += 1;
                packet_count += 1;
                idx += 2;
            }
            SDMA_OP_CONST_FILL => {
                // Header allows `sw` [17:16] and `fillsize` [31:30].
                if sub_op != 0 || (hdr & 0x3FFC_0000) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx,
                        opcode,
                        word: hdr,
                    });
                }
                if remaining < 5 {
                    return Err(SdmaValidationError::TruncatedPacket {
                        offset: idx,
                        opcode,
                        needed_dwords: 5,
                        remaining_dwords: remaining,
                    });
                }
                let count_word = words[idx + 4];
                if (count_word & !SDMA_V3_COUNT_MASK) != 0 {
                    return Err(SdmaValidationError::ReservedBitsNonZero {
                        offset: idx + 4,
                        opcode,
                        word: count_word,
                    });
                }
                let byte_count = count_word & SDMA_V3_COUNT_MASK;
                if byte_count == 0 || byte_count > SDMA_V3_FILL_MAX_BYTES || (byte_count & 3) != 0 {
                    return Err(SdmaValidationError::InvalidByteCount {
                        offset: idx,
                        opcode,
                        count: byte_count,
                    });
                }
                check_sdma_va(
                    idx,
                    opcode,
                    words[idx + 1],
                    words[idx + 2],
                    u64::from(byte_count),
                    4,
                )?;
                const_fill_count += 1;
                total_fill_bytes = total_fill_bytes.saturating_add(u64::from(byte_count));
                packet_count += 1;
                idx += 5;
            }
            other => {
                return Err(SdmaValidationError::UnsupportedOpcode {
                    offset: idx,
                    opcode: other,
                    sub_op,
                });
            }
        }
    }

    Ok(DecodedSdmaV3Ib {
        total_dwords: words.len(),
        packet_count,
        nop_dwords,
        copy_count,
        total_copy_bytes,
        write_count,
        total_write_dwords,
        const_fill_count,
        total_fill_bytes,
        fence_count,
        last_fence_seq,
        trap_count,
        indirect_count,
    })
}

/// Validates an SDMA v3.0 packet sequence and pushes it directly onto a Polaris
/// `Sdma(0 | 1)` ring, returning both the decoded summary and the byte-addressed
/// [`DoorbellCommit`] descriptor.
pub fn submit_sdma_direct<const CAP: usize>(
    ring: &mut PolarisRing<CAP>,
    packets: &[u32],
) -> DriverResult<(DecodedSdmaV3Ib, DoorbellCommit)> {
    if !matches!(ring.kind(), PolarisRingKind::Sdma(0 | 1)) {
        return Err(DriverError::InvalidArgument);
    }
    let decoded = validate_sdma_v3_ib(packets).map_err(|_| DriverError::InvalidArgument)?;
    let commit = ring.push_packet(packets)?;
    Ok((decoded, commit))
}

/// Validates an SDMA v3.0 Indirect Buffer and pushes a complete Polaris 10 SDMA
/// ring submission frame (`INDIRECT` + hang-workaround `NOP` + `FENCE` + `TRAP`,
/// matching `sdma_v3_0_ring_emit_ib` + `sdma_v3_0_ring_emit_fence`) onto an
/// `Sdma(0 | 1)` ring.
pub fn submit_sdma_indirect_job<const CAP: usize>(
    ring: &mut PolarisRing<CAP>,
    vmid: u8,
    ib_va: GpuVa,
    ib_words: &[u32],
    fence_va: GpuVa,
    fence_seq: u32,
    trap_ctx: u32,
) -> DriverResult<(DecodedSdmaV3Ib, DoorbellCommit)> {
    if !matches!(ring.kind(), PolarisRingKind::Sdma(0 | 1)) {
        return Err(DriverError::InvalidArgument);
    }
    let decoded = validate_sdma_v3_ib(ib_words).map_err(|_| DriverError::InvalidArgument)?;
    let mut frame = [0u32; 16];
    let mut b = SdmaV3Builder::new(&mut frame);
    b.emit_indirect(vmid, ib_va, ib_words.len() as u32)?;
    b.emit_nop()?; // SDMA v3.0 fence hang workaround (`sdma_v3_0.c:493`)
    b.emit_fence(fence_va, fence_seq)?;
    b.emit_trap(trap_ctx)?;
    b.pad_to_dwords(SDMA_V3_IB_ALIGN_DWORDS, false)?;
    let frame_words = b.as_dwords();
    // Self-check generated ring frame before pushing to ring.
    validate_sdma_v3_ib(frame_words).map_err(|_| DriverError::InvalidArgument)?;
    let commit = ring.push_packet(frame_words)?;
    Ok((decoded, commit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::AMDGPU_DOORBELL_SDMA_ENGINE0;

    #[test]
    fn encodes_and_validates_all_core_sdma_v3_packets() {
        let mut buf = [0u32; 64];
        let mut b = SdmaV3Builder::new(&mut buf);

        b.emit_copy_linear(
            GpuVa::new(0x0000_0001_0000_0000),
            GpuVa::new(0x0000_0002_0000_0000),
            4096,
        )
        .expect("copy linear");
        b.emit_const_fill(GpuVa::new(0x0000_0002_0001_0000), 0xDEAD_BEEF, 256)
            .expect("const fill");
        b.emit_write_linear(
            GpuVa::new(0x0000_0003_0000_0000),
            &[0x1122_3344, 0x5566_7788],
        )
        .expect("write linear");
        b.emit_nop().expect("nop wa");
        b.emit_fence(GpuVa::new(0x0000_0000_0010_0000), 42)
            .expect("fence");
        b.emit_trap(0x0000_0007).expect("trap");
        b.pad_to_dwords(8, true).expect("pad 8 dw");

        let words = b.as_dwords();
        assert!(words.len().is_multiple_of(8));
        // Verify exact SDMA v3.0 copy linear raw byte_count (4096, NOT 4095)
        assert_eq!(words[0], 0x0000_0001); // OP_COPY | SUBOP_COPY_LINEAR
        assert_eq!(words[1], 4096);
        assert_eq!(words[2], 0);
        assert_eq!(words[3], 0x0000_0000);
        assert_eq!(words[4], 0x0000_0001);
        assert_eq!(words[5], 0x0000_0000);
        assert_eq!(words[6], 0x0000_0002);

        let decoded = validate_sdma_v3_ib(words).expect("valid sdma ib");
        assert_eq!(decoded.copy_count, 1);
        assert_eq!(decoded.total_copy_bytes, 4096);
        assert_eq!(decoded.const_fill_count, 1);
        assert_eq!(decoded.total_fill_bytes, 256);
        assert_eq!(decoded.write_count, 1);
        assert_eq!(decoded.total_write_dwords, 2);
        assert_eq!(decoded.fence_count, 1);
        assert_eq!(decoded.last_fence_seq, Some(42));
        assert_eq!(decoded.trap_count, 1);
    }

    #[test]
    fn rejects_invalid_counts_alignments_and_out_of_range_40bit_vas() {
        let mut buf = [0u32; 16];
        let mut b = SdmaV3Builder::new(&mut buf);
        // Zero copy size rejected
        assert_eq!(
            b.emit_copy_linear(GpuVa::new(0x1000), GpuVa::new(0x2000), 0),
            Err(DriverError::InvalidArgument)
        );
        // Exceeding 0x3fffe0 hardware max rejected
        assert_eq!(
            b.emit_copy_linear(
                GpuVa::new(0x1000),
                GpuVa::new(0x2000),
                SDMA_V3_COPY_MAX_BYTES + 1
            ),
            Err(DriverError::InvalidArgument)
        );
        // Crossing 40-bit VA limit rejected
        assert_eq!(
            b.emit_copy_linear(GpuVa::new((1u64 << 40) - 16), GpuVa::new(0x2000), 32),
            Err(DriverError::OutOfBounds)
        );
        // Unaligned fence address rejected
        assert_eq!(
            b.emit_fence(GpuVa::new(0x1002), 1),
            Err(DriverError::InvalidAlignment)
        );
        // Unaligned const_fill count rejected
        assert_eq!(
            b.emit_const_fill(GpuVa::new(0x1000), 0xAA, 6),
            Err(DriverError::InvalidArgument)
        );

        // Validator rejects raw malformed copy with byte_count = 0
        let bad_copy = [0x0000_0001u32, 0, 0, 0x1000, 0, 0x2000, 0, 0];
        assert_eq!(
            validate_sdma_v3_ib(&bad_copy),
            Err(SdmaValidationError::InvalidByteCount {
                offset: 0,
                opcode: SDMA_OP_COPY,
                count: 0,
            })
        );

        // Validator rejects > 40-bit VA
        let bad_va = [0x0000_0001u32, 64, 0, 0x1000, 0x0000_0100, 0x2000, 0, 0];
        assert!(matches!(
            validate_sdma_v3_ib(&bad_va),
            Err(SdmaValidationError::AddressOutOfRange {
                opcode: SDMA_OP_COPY,
                ..
            })
        ));
    }

    #[test]
    fn submits_validated_sdma_job_to_polaris_sdma_ring() {
        let mut ib_buf = [0u32; 16];
        let mut b = SdmaV3Builder::new(&mut ib_buf);
        b.emit_copy_linear(GpuVa::new(0x10000), GpuVa::new(0x20000), 1024)
            .expect("copy");
        b.pad_to_dwords(8, false).expect("pad");

        let mut sdma0 = PolarisRing::<64>::new(PolarisRingKind::Sdma(0)).expect("sdma0");
        let (decoded, commit) = submit_sdma_indirect_job(
            &mut sdma0,
            2,
            GpuVa::new(0x0000_0001_0000_0000),
            b.as_dwords(),
            GpuVa::new(0x0000_0000_0008_0000),
            99,
            0x12,
        )
        .expect("submit indirect");

        assert_eq!(decoded.total_copy_bytes, 1024);
        assert_eq!(commit.doorbell_index, AMDGPU_DOORBELL_SDMA_ENGINE0);
        assert_eq!(commit.dwords_emitted, 16);
        assert_eq!(commit.wptr_value, 16 * 4); // byte-addressed SDMA v3.0 doorbell!

        // Must reject non-SDMA rings
        let mut gfx = PolarisRing::<64>::new(PolarisRingKind::Gfx).expect("gfx");
        assert_eq!(
            submit_sdma_direct(&mut gfx, b.as_dwords()),
            Err(DriverError::InvalidArgument)
        );
    }
}
