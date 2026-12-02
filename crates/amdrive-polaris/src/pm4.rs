//! PM4 Type-3 compute command packet encoder and Polaris 10 (`gfx803`) compute
//! Indirect Buffer (IB) builder.
//!
//! Verified sources (`torvalds/linux@693c2e04`):
//! - `drivers/gpu/drm/amd/amdgpu/vid.h`
//! - `drivers/gpu/drm/amd/include/asic_reg/gca/gfx_8_0_d.h`
//! - `drivers/gpu/drm/amd/include/asic_reg/gca/gfx_8_0_sh_mask.h`
//! - `drivers/gpu/drm/amd/amdgpu/gfx_v8_0.c`

use amdrive_core::{DriverError, DriverResult, GpuVa};

pub const PACKET_TYPE3: u32 = 3;

/// Verified PM4 Type-3 opcodes (`vid.h`).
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

/// Single-DWORD Type-3 NOP padding word (`gfx_v8_0.c`: `PACKET3(PACKET3_NOP, 0x3FFF)`).
pub const PM4_NOP_PAD_DWORD: u32 = 0xFFFF_1000;

/// Verified SH register DWORD base range (`vid.h`).
pub const SET_SH_REG_START: u32 = 0x0000_2C00;
pub const SET_SH_REG_END: u32 = 0x0000_3000;

/// Verified Polaris 10 (`gfx803`) compute SH register offsets (`gfx_8_0_d.h`).
pub const MM_COMPUTE_DISPATCH_INITIATOR: u32 = 0x2E00;
pub const MM_COMPUTE_START_X: u32 = 0x2E04;
pub const MM_COMPUTE_START_Y: u32 = 0x2E05;
pub const MM_COMPUTE_START_Z: u32 = 0x2E06;
pub const MM_COMPUTE_NUM_THREAD_X: u32 = 0x2E07;
pub const MM_COMPUTE_NUM_THREAD_Y: u32 = 0x2E08;
pub const MM_COMPUTE_NUM_THREAD_Z: u32 = 0x2E09;
pub const MM_COMPUTE_PGM_LO: u32 = 0x2E0C;
pub const MM_COMPUTE_PGM_HI: u32 = 0x2E0D;
pub const MM_COMPUTE_PGM_RSRC1: u32 = 0x2E12;
pub const MM_COMPUTE_PGM_RSRC2: u32 = 0x2E13;
pub const MM_COMPUTE_RESOURCE_LIMITS: u32 = 0x2E15;
pub const MM_COMPUTE_STATIC_THREAD_MGMT_SE0: u32 = 0x2E16;
pub const MM_COMPUTE_STATIC_THREAD_MGMT_SE1: u32 = 0x2E17;
pub const MM_COMPUTE_TMPRING_SIZE: u32 = 0x2E18;
pub const MM_COMPUTE_STATIC_THREAD_MGMT_SE2: u32 = 0x2E19;
pub const MM_COMPUTE_STATIC_THREAD_MGMT_SE3: u32 = 0x2E1A;
pub const MM_COMPUTE_USER_DATA_0: u32 = 0x2E40;

/// Verified `COMPUTE_DISPATCH_INITIATOR` bits (`gfx_8_0_sh_mask.h`).
pub const COMPUTE_SHADER_EN: u32 = 1 << 0;
pub const COMPUTE_PARTIAL_TG_EN: u32 = 1 << 1;
pub const COMPUTE_FORCE_START_AT_000: u32 = 1 << 2;

/// Verified `COMPUTE_PGM_RSRC2` `LDS_SIZE` bitfield (`gfx_8_0_sh_mask.h`):
/// bits `[23:15]`, measured in 128-DWORD (512-byte) granules on `gfx803`.
pub const COMPUTE_PGM_RSRC2_LDS_SIZE_SHIFT: u32 = 15;
pub const COMPUTE_PGM_RSRC2_LDS_SIZE_MASK: u32 = 0x00FF_8000;
pub const POLARIS_LDS_GRANULE_BYTES: u32 = 512;
pub const POLARIS_MAX_LDS_BYTES: u32 = 65_536;

/// Verified `PACKET3_ACQUIRE_MEM` cache control bits (`vid.h`, `gfx_v8_0.c`).
pub const PACKET3_TC_WB_ACTION_ENA: u32 = 1 << 18;
pub const PACKET3_TCL1_ACTION_ENA: u32 = 1 << 22;
pub const PACKET3_TC_ACTION_ENA: u32 = 1 << 23;
pub const PACKET3_SH_KCACHE_ACTION_ENA: u32 = 1 << 27;
pub const PACKET3_SH_ICACHE_ACTION_ENA: u32 = 1 << 29;
pub const POLARIS_FULL_COMPUTE_CACHE_SYNC: u32 = PACKET3_TC_WB_ACTION_ENA
    | PACKET3_TCL1_ACTION_ENA
    | PACKET3_TC_ACTION_ENA
    | PACKET3_SH_KCACHE_ACTION_ENA
    | PACKET3_SH_ICACHE_ACTION_ENA;

/// Verified `PACKET3_EVENT_WRITE` payload for `CS_PARTIAL_FLUSH` (`gfx_v8_0.c`):
/// `EVENT_TYPE(7) | EVENT_INDEX(4)`.
pub const EVENT_WRITE_CS_PARTIAL_FLUSH: u32 = (4 << 8) | 7;

/// Shader-type compute flag (bit 1 of PM4 Type-3 header, `vid.h`: `PACKET3_COMPUTE`).
pub const PACKET3_SHADER_TYPE_COMPUTE: u32 = 1 << 1;

/// Encodes a PM4 Type-3 header word: `PACKET3(op, payload_dwords - 1)`.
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

/// Updates the `LDS_SIZE` field (`bits [23:15]`, 512-byte granules) of
/// `COMPUTE_PGM_RSRC2` to cover `total_lds_bytes` (static + dynamic LDS).
pub fn encode_rsrc2_with_lds(base_rsrc2: u32, total_lds_bytes: u32) -> DriverResult<u32> {
    if total_lds_bytes > POLARIS_MAX_LDS_BYTES {
        return Err(DriverError::InvalidArgument);
    }
    let granules = total_lds_bytes.div_ceil(POLARIS_LDS_GRANULE_BYTES);
    let existing =
        (base_rsrc2 & COMPUTE_PGM_RSRC2_LDS_SIZE_MASK) >> COMPUTE_PGM_RSRC2_LDS_SIZE_SHIFT;
    let effective = granules.max(existing);
    if effective > 0x1ff {
        return Err(DriverError::InvalidArgument);
    }
    Ok((base_rsrc2 & !COMPUTE_PGM_RSRC2_LDS_SIZE_MASK)
        | (effective << COMPUTE_PGM_RSRC2_LDS_SIZE_SHIFT))
}

/// 64-byte HSA AQL kernel dispatch packet (`hsa_kernel_dispatch_packet_t`)
/// referenced by LLVM `amdgcn-amd-amdhsa` via `@llvm.amdgcn.dispatch.ptr()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HsaDispatchPacket {
    pub header: u16,
    pub setup: u16,
    pub workgroup_size_x: u16,
    pub workgroup_size_y: u16,
    pub workgroup_size_z: u16,
    pub reserved0: u16,
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub private_segment_size: u32,
    pub group_segment_size: u32,
    pub kernel_object: u64,
    pub kernarg_address: u64,
    pub reserved2: u64,
    pub completion_signal: u64,
}

impl HsaDispatchPacket {
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..2].copy_from_slice(&self.header.to_le_bytes());
        out[2..4].copy_from_slice(&self.setup.to_le_bytes());
        out[4..6].copy_from_slice(&self.workgroup_size_x.to_le_bytes());
        out[6..8].copy_from_slice(&self.workgroup_size_y.to_le_bytes());
        out[8..10].copy_from_slice(&self.workgroup_size_z.to_le_bytes());
        out[10..12].copy_from_slice(&self.reserved0.to_le_bytes());
        out[12..16].copy_from_slice(&self.grid_size_x.to_le_bytes());
        out[16..20].copy_from_slice(&self.grid_size_y.to_le_bytes());
        out[20..24].copy_from_slice(&self.grid_size_z.to_le_bytes());
        out[24..28].copy_from_slice(&self.private_segment_size.to_le_bytes());
        out[28..32].copy_from_slice(&self.group_segment_size.to_le_bytes());
        out[32..40].copy_from_slice(&self.kernel_object.to_le_bytes());
        out[40..48].copy_from_slice(&self.kernarg_address.to_le_bytes());
        out[48..56].copy_from_slice(&self.reserved2.to_le_bytes());
        out[56..64].copy_from_slice(&self.completion_signal.to_le_bytes());
        out
    }
}

/// Complete validated parameters for emitting a Polaris 10 (`gfx803`) compute dispatch IB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeDispatchDesc<'a> {
    pub code_va: GpuVa,
    pub pgm_rsrc1: u32,
    pub pgm_rsrc2: u32,
    pub total_lds_bytes: u32,
    pub user_sgprs: &'a [u32],
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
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

    /// Emits `PACKET3_NOP` with `payload_dwords` zeroed payload words (minimum 1).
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

    /// Pads the IB length up to a multiple of `align_dwords` (must be power of two)
    /// using verified single-DWORD `PM4_NOP_PAD_DWORD` (`0xFFFF_1000`).
    pub fn pad_to_dwords(&mut self, align_dwords: usize) -> DriverResult<()> {
        if !align_dwords.is_power_of_two() {
            return Err(DriverError::InvalidAlignment);
        }
        let rem = self.len & (align_dwords - 1);
        if rem != 0 {
            let pad = align_dwords - rem;
            if self.len + pad > self.buf.len() {
                return Err(DriverError::BufferTooSmall);
            }
            for _ in 0..pad {
                self.push(PM4_NOP_PAD_DWORD)?;
            }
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

    /// Emits `PACKET3_EVENT_WRITE` (`0x46`) with `CS_PARTIAL_FLUSH` (`0x0000_0407`)
    /// to wait until all in-flight compute wavefronts retire.
    pub fn emit_cs_partial_flush(&mut self) -> DriverResult<()> {
        let hdr = packet3_header(PACKET3_EVENT_WRITE, 1, false)?;
        if self.len + 2 > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        self.push(hdr)?;
        self.push(EVENT_WRITE_CS_PARTIAL_FLUSH)?;
        Ok(())
    }

    /// Emits `PACKET3_ACQUIRE_MEM` (`0x58`, `gfx_v8_0_emit_mem_sync_compute`) for full
    /// Polaris compute cache invalidation/writeback (`ICACHE | KCACHE | TCL1 | TC | TC_WB`).
    pub fn emit_acquire_mem(&mut self, cp_coher_cntl: u32) -> DriverResult<()> {
        let hdr = packet3_header(PACKET3_ACQUIRE_MEM, 6, false)?;
        if self.len + 7 > self.buf.len() {
            return Err(DriverError::BufferTooSmall);
        }
        self.push(hdr)?;
        self.push(cp_coher_cntl)?;
        self.push(0xFFFF_FFFF)?; // CP_COHER_SIZE
        self.push(0x0000_00FF)?; // CP_COHER_SIZE_HI
        self.push(0)?; // CP_COHER_BASE
        self.push(0)?; // CP_COHER_BASE_HI
        self.push(0x0000_000A)?; // POLL_INTERVAL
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

    /// Emits a complete, 32-byte-aligned Polaris 10 (`gfx803`) compute dispatch
    /// Indirect Buffer (pre-sync -> SH state -> user SGPRs -> `DISPATCH_DIRECT`
    /// -> `CS_PARTIAL_FLUSH` -> post-sync -> 8-DWORD alignment padding).
    pub fn emit_compute_dispatch_ib(&mut self, desc: &ComputeDispatchDesc<'_>) -> DriverResult<()> {
        if desc.code_va.is_null() || !desc.code_va.is_aligned(256) {
            return Err(DriverError::InvalidAlignment);
        }
        if desc.user_sgprs.len() > 16 {
            return Err(DriverError::InvalidArgument);
        }
        if desc.block_dim[0] == 0
            || desc.block_dim[1] == 0
            || desc.block_dim[2] == 0
            || desc.grid_dim[0] == 0
            || desc.grid_dim[1] == 0
            || desc.grid_dim[2] == 0
        {
            return Err(DriverError::InvalidArgument);
        }
        let rsrc2 = encode_rsrc2_with_lds(desc.pgm_rsrc2, desc.total_lds_bytes)?;
        let pgm_addr = desc.code_va.raw() >> 8;

        // 1. Invalidate instruction/scalar/L1/L2 caches before reading freshly uploaded code/args.
        self.emit_acquire_mem(POLARIS_FULL_COMPUTE_CACHE_SYNC)?;

        // 2. Enable all CUs across all 4 Shader Engines and reset resource limits / scratch ring.
        self.emit_set_sh_reg(
            MM_COMPUTE_RESOURCE_LIMITS,
            &[0, 0xFFFF_FFFF, 0xFFFF_FFFF, 0, 0xFFFF_FFFF, 0xFFFF_FFFF],
        )?;

        // 3. Reset workgroup start offset and program thread block dimensions.
        self.emit_set_sh_reg(
            MM_COMPUTE_START_X,
            &[
                0,
                0,
                0,
                desc.block_dim[0],
                desc.block_dim[1],
                desc.block_dim[2],
            ],
        )?;

        // 4. Program shader entry VA (>> 8) and hardware resource descriptors (RSRC1/RSRC2).
        self.emit_set_sh_reg(
            MM_COMPUTE_PGM_LO,
            &[pgm_addr as u32, (pgm_addr >> 32) as u32],
        )?;
        self.emit_set_sh_reg(MM_COMPUTE_PGM_RSRC1, &[desc.pgm_rsrc1, rsrc2])?;

        // 5. Program user SGPRs (`COMPUTE_USER_DATA_0..N`) per AMDHSA kernel_code_properties.
        if !desc.user_sgprs.is_empty() {
            self.emit_set_sh_reg(MM_COMPUTE_USER_DATA_0, desc.user_sgprs)?;
        }

        // 6. Dispatch compute grid (`COMPUTE_SHADER_EN | FORCE_START_AT_000`).
        self.emit_dispatch_direct(
            desc.grid_dim[0],
            desc.grid_dim[1],
            desc.grid_dim[2],
            COMPUTE_SHADER_EN | COMPUTE_FORCE_START_AT_000,
        )?;

        // 7. Wait for every wavefront to finish and write back dirty L1/L2 cache lines to VRAM.
        self.emit_cs_partial_flush()?;
        self.emit_acquire_mem(POLARIS_FULL_COMPUTE_CACHE_SYNC)?;

        // 8. Align IB size to 32 bytes (8 DWORDs, verified via live AMDGPU_INFO_HW_IP_INFO).
        self.pad_to_dwords(8)?;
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
        pm4.emit_dispatch_direct(64, 1, 1, COMPUTE_SHADER_EN)
            .expect("dispatch emit");
        let words = pm4.as_dwords();
        assert_eq!(words.len(), 5);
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
        assert_eq!(w[0], 0xC002_7602);
        assert_eq!(w[1], 0x2E00 - SET_SH_REG_START);
        assert_eq!(w[2], 0x1234);
        assert_eq!(w[3], 0x5678);
        assert_eq!(w[4], 0xC002_3F00);
        assert_eq!(w[5], 0x0000_1000);
        assert_eq!(w[6], 0x0000_0002);
        assert_eq!(w[7], 128);
    }

    #[test]
    fn emits_complete_32byte_aligned_polaris_compute_dispatch_ib() {
        let mut storage = [0u32; 128];
        let mut pm4 = Pm4Builder::new(&mut storage);
        let user_sgprs = [0u32; 14];
        pm4.emit_compute_dispatch_ib(&ComputeDispatchDesc {
            code_va: GpuVa::new(0x0001_0000_0100),
            pgm_rsrc1: 0x00af_0081,
            pgm_rsrc2: 0x0000_139c,
            total_lds_bytes: 1024,
            user_sgprs: &user_sgprs,
            grid_dim: [1024, 1, 1],
            block_dim: [64, 1, 1],
        })
        .expect("compute IB");
        let words = pm4.as_dwords();
        assert!(words.len().is_multiple_of(8));
        assert_eq!(words[0], 0xC005_5800); // PACKET3_ACQUIRE_MEM
        assert_eq!(words[1], POLARIS_FULL_COMPUTE_CACHE_SYNC);
        assert_eq!(
            encode_rsrc2_with_lds(0x0000_139c, 1024),
            Ok(0x0000_139c | (2 << 15))
        );
    }
}
