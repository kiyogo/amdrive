//! PM4 Type-3 compute command packet encoder for AMD VI / Polaris (`gfx803`).
//!
//! Source: `torvalds/linux/drivers/gpu/drm/amd/amdgpu/vid.h`
//! (`commit 693c2e04e3f1d4c59af236e1211b7b8cb165a790`).

use amdrive_core::{DriverError, DriverResult, GpuVa};

pub const PACKET_TYPE3: u32 = 3;

/// Verified PM4 Type-3 opcodes from Linux `vid.h`.
pub const PACKET3_NOP: u8 = 0x10;
pub const PACKET3_DISPATCH_DIRECT: u8 = 0x15;
pub const PACKET3_DISPATCH_INDIRECT: u8 = 0x16;
pub const PACKET3_WRITE_DATA: u8 = 0x37;
pub const PACKET3_WAIT_REG_MEM: u8 = 0x3C;
pub const PACKET3_INDIRECT_BUFFER: u8 = 0x3F;
pub const PACKET3_EVENT_WRITE: u8 = 0x46;
pub const PACKET3_RELEASE_MEM: u8 = 0x49;
pub const PACKET3_ACQUIRE_MEM: u8 = 0x58;
pub const PACKET3_SET_SH_REG: u8 = 0x76;

/// Verified SH register DWORD base offset (`vid.h`: `PACKET3_SET_SH_REG_START`).
pub const SET_SH_REG_START: u32 = 0x0000_2C00;
pub const SET_SH_REG_END: u32 = 0x0000_3000;

/// Shader-type compute flag (bit 1 of PM4 Type-3 header).
pub const PACKET3_SHADER_TYPE_COMPUTE: u32 = 1 << 1;

/// Encodes a PM4 Type-3 header word: `PACKET3(op, payload_dwords - 1)`.
///
/// `payload_dwords` must be in `1..=16384`.
pub const fn packet3_header(
    opcode: u8,
    payload_dwords: usize,
    compute_shader: bool,
) -> DriverResult<u32> {
    if payload_dwords == 0 || payload_dwords > 0x4000 {
        return Err(DriverError::InvalidArgument);
    }
    let count = (payload_dwords - 1) as u32;
    let shader_bit = if compute_shader {
        PACKET3_SHADER_TYPE_COMPUTE
    } else {
        0
    };
    Ok((PACKET_TYPE3 << 30) | ((count & 0x3fff) << 16) | ((opcode as u32) << 8) | shader_bit)
}

/// Fixed-capacity `no_std` PM4 DWORD ring/IB builder.
#[derive(Debug)]
pub struct Pm4Builder<'a> {
    buf: &'a mut [u32],
    len: usize,
}

impl<'a> Pm4Builder<'a> {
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

    /// Emits `PACKET3_NOP` with `extra_dwords` zeroed payload words (minimum 1).
    pub fn emit_nop(&mut self, payload_dwords: usize) -> DriverResult<()> {
        let hdr = packet3_header(PACKET3_NOP, payload_dwords, false)?;
        if self.len + 1 + payload_dwords > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        self.push(hdr)?;
        for _ in 0..payload_dwords {
            self.push(0)?;
        }
        Ok(())
    }

    /// Emits `PACKET3_SET_SH_REG` for contiguous compute SH registers starting at
    /// `reg_offset` (must lie within `SET_SH_REG_START..SET_SH_REG_END`).
    pub fn emit_set_sh_reg(&mut self, reg_offset: u32, values: &[u32]) -> DriverResult<()> {
        if values.is_empty()
            || !(SET_SH_REG_START..SET_SH_REG_END).contains(&reg_offset)
            || reg_offset.saturating_add(values.len() as u32) > SET_SH_REG_END
        {
            return Err(DriverError::InvalidArgument);
        }
        let payload = 1 + values.len();
        let hdr = packet3_header(PACKET3_SET_SH_REG, payload, true)?;
        if self.len + 1 + payload > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        self.push(hdr)?;
        self.push(reg_offset - SET_SH_REG_START)?;
        for &v in values {
            self.push(v)?;
        }
        Ok(())
    }

    /// Emits `PACKET3_DISPATCH_DIRECT` (`0x15`) with grid dimensions `(dim_x, dim_y, dim_z)`
    /// and hardware `dispatch_initiator` word.
    pub fn emit_dispatch_direct(
        &mut self,
        dim_x: u32,
        dim_y: u32,
        dim_z: u32,
        dispatch_initiator: u32,
    ) -> DriverResult<()> {
        if dim_x == 0 || dim_y == 0 || dim_z == 0 {
            return Err(DriverError::InvalidArgument);
        }
        let hdr = packet3_header(PACKET3_DISPATCH_DIRECT, 4, true)?;
        if self.len + 5 > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        self.push(hdr)?;
        self.push(dim_x)?;
        self.push(dim_y)?;
        self.push(dim_z)?;
        self.push(dispatch_initiator)?;
        Ok(())
    }

    /// Emits `PACKET3_INDIRECT_BUFFER` (`0x3F`) pointing to an IB at `ib_va`
    /// (must be 4-byte aligned and non-null) of `ib_dwords` DWORDs.
    pub fn emit_indirect_buffer(&mut self, ib_va: GpuVa, ib_dwords: u32) -> DriverResult<()> {
        if ib_va.is_null() || !ib_va.is_aligned(4) || ib_dwords == 0 || ib_dwords > 0x000F_FFFF {
            return Err(DriverError::InvalidArgument);
        }
        let hdr = packet3_header(PACKET3_INDIRECT_BUFFER, 3, false)?;
        if self.len + 4 > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        let raw = ib_va.raw();
        self.push(hdr)?;
        self.push((raw as u32) & 0xFFFF_FFFC)?;
        self.push((raw >> 32) as u32)?;
        self.push(ib_dwords & 0x000F_FFFF)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_dispatch_direct_packet3_accurately() {
        let mut storage = [0u32; 16];
        let mut pm4 = Pm4Builder::new(&mut storage);
        pm4.emit_dispatch_direct(64, 1, 1, 0x0000_0001)
            .expect("dispatch emit");
        let words = pm4.as_dwords();
        assert_eq!(words.len(), 5);
        // type=3 (0xC000_0000), count=3 (0x0003_0000), op=0x15 (0x0000_1500), compute=2
        assert_eq!(words[0], 0xC003_1502);
        assert_eq!(words[1], 64);
        assert_eq!(words[2], 1);
        assert_eq!(words[3], 1);
        assert_eq!(words[4], 1);
    }

    #[test]
    fn rejects_out_of_range_sh_reg_and_zero_grid() {
        let mut storage = [0u32; 8];
        let mut pm4 = Pm4Builder::new(&mut storage);
        assert_eq!(
            pm4.emit_set_sh_reg(0x2000, &[1]),
            Err(DriverError::InvalidArgument)
        );
        assert_eq!(
            pm4.emit_dispatch_direct(0, 1, 1, 1),
            Err(DriverError::InvalidArgument)
        );
    }

    #[test]
    fn encodes_set_sh_reg_and_indirect_buffer() {
        let mut storage = [0u32; 16];
        let mut pm4 = Pm4Builder::new(&mut storage);
        pm4.emit_set_sh_reg(0x2E00, &[0x1234, 0x5678])
            .expect("set_sh_reg");
        pm4.emit_indirect_buffer(GpuVa::new(0x0000_0002_0000_1000), 128)
            .expect("ib");
        let w = pm4.as_dwords();
        assert_eq!(w[0], 0xC002_7602); // count=2 (reg + 2 vals - 1), op=0x76, compute=2
        assert_eq!(w[1], 0x2E00 - SET_SH_REG_START);
        assert_eq!(w[2], 0x1234);
        assert_eq!(w[3], 0x5678);
        assert_eq!(w[4], 0xC002_3F00); // count=2, op=0x3F
        assert_eq!(w[5], 0x0000_1000);
        assert_eq!(w[6], 0x0000_0002);
        assert_eq!(w[7], 128);
    }
}
