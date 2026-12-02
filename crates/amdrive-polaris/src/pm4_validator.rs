//! Offline Polaris 10 (`gfx803`) PM4 Type-3 Compute Indirect Buffer (IB)
//! disassembler and structural conformance validator.
//!
//! Designed strictly for offline verification (Rule #8 & #24) so every packet,
//! SH register write, alignment constraint, cache barrier, LDS allocation, and
//! scratch/user-SGPR invariant is verified without touching live display GPU rings.
//!
//! Verified sources:
//! - `torvalds/linux@693c2e04`: `vid.h`, `gfx_v8_0.c`, `gfx_8_0_d.h`, `gfx_8_0_sh_mask.h`
//! - `mesa/mesa@111f037e`: `src/amd/vulkan/radv_cmd_buffer.c`, `src/amd/common/ac_debug.c`

use crate::PolarisHal;
use crate::pm4::{
    COMPUTE_PGM_RSRC2_LDS_SIZE_MASK, COMPUTE_PGM_RSRC2_LDS_SIZE_SHIFT, COMPUTE_SHADER_EN,
    EVENT_WRITE_CS_PARTIAL_FLUSH, MM_COMPUTE_NUM_THREAD_X, MM_COMPUTE_NUM_THREAD_Y,
    MM_COMPUTE_NUM_THREAD_Z, MM_COMPUTE_PGM_HI, MM_COMPUTE_PGM_LO, MM_COMPUTE_PGM_RSRC1,
    MM_COMPUTE_PGM_RSRC2, MM_COMPUTE_STATIC_THREAD_MGMT_SE0, MM_COMPUTE_STATIC_THREAD_MGMT_SE1,
    MM_COMPUTE_STATIC_THREAD_MGMT_SE2, MM_COMPUTE_STATIC_THREAD_MGMT_SE3, MM_COMPUTE_TMPRING_SIZE,
    MM_COMPUTE_USER_DATA_0, PACKET_TYPE3, PACKET3_ACQUIRE_MEM, PACKET3_DISPATCH_DIRECT,
    PACKET3_EVENT_WRITE, PACKET3_INDIRECT_BUFFER, PACKET3_NOP, PACKET3_SET_SH_REG,
    PM4_NOP_PAD_DWORD, POLARIS_LDS_GRANULE_BYTES, POLARIS_MAX_LDS_BYTES, SET_SH_REG_END,
    SET_SH_REG_START,
};
use crate::vm::POLARIS_MAX_VA_BITS;

/// Polaris 10 compute IB size alignment in DWORDs (`32 bytes = 8 DWORDs`,
/// verified via live `AMDGPU_INFO_HW_IP_INFO` on RX 590 GME).
pub const POLARIS_COMPUTE_IB_ALIGN_DWORDS: usize = 8;

/// Maximum LDS granules on Polaris 10 (`65536 / 512 = 128`).
pub const POLARIS_MAX_LDS_GRANULES: u32 = POLARIS_MAX_LDS_BYTES / POLARIS_LDS_GRANULE_BYTES;

/// Structural or hardware-invariant failure detected in a Polaris 10 PM4 IB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pm4ValidationError {
    EmptyIb,
    UnalignedIbLength {
        dwords: usize,
        required_align_dwords: usize,
    },
    InvalidPacketType {
        offset: usize,
        word: u32,
    },
    TruncatedPacket {
        offset: usize,
        opcode: u8,
        needed_dwords: usize,
        remaining_dwords: usize,
    },
    UnsupportedOpcode {
        offset: usize,
        opcode: u8,
    },
    InvalidPacketPayloadLength {
        offset: usize,
        opcode: u8,
        expected: usize,
        actual: usize,
    },
    ShRegOutOfRange {
        offset: usize,
        reg_offset: u32,
        count: usize,
    },
    InvalidDispatchDimensions {
        offset: usize,
        dim: [u32; 3],
    },
    MissingDispatchShaderEnable {
        offset: usize,
        initiator: u32,
    },
    InvalidBlockDimensions {
        dim: [u32; 3],
    },
    InvalidAcquireMemMask {
        offset: usize,
    },
    MissingPreCacheSync,
    MissingPostCacheSync,
    MissingCsPartialFlush,
    MissingDispatchDirect,
    MissingShaderProgramAddress,
    ShaderAddressOutOfRange {
        code_va: u64,
    },
    MissingPgmRsrc,
    UserSgprCountMismatch {
        declared_in_rsrc2: u32,
        written_user_sgprs: u32,
    },
    LdsSizeExceeded {
        granules: u32,
        max_granules: u32,
    },
    ScratchEnabledWithoutTmpring,
}

/// Summary of a validated Polaris 10 (`gfx803`) compute Indirect Buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedComputeIb {
    pub total_dwords: usize,
    pub packet_count: usize,
    pub pad_nop_count: usize,
    pub has_pre_cache_sync: bool,
    pub has_post_cache_sync: bool,
    pub has_cs_partial_flush: bool,
    pub dispatch_count: usize,
    pub code_va: u64,
    pub pgm_rsrc1: u32,
    pub pgm_rsrc2: u32,
    pub tmpring_size: u32,
    pub block_dim: [u32; 3],
    pub grid_dim: [u32; 3],
    pub dispatch_initiator: u32,
    pub declared_user_sgprs: u32,
    pub written_user_sgprs: u32,
    pub lds_bytes: u32,
    pub static_cu_masks: [u32; 4],
}

/// Parses and validates a Polaris 10 (`gfx803`) compute dispatch PM4 IB word-by-word.
pub fn validate_polaris_compute_ib(words: &[u32]) -> Result<DecodedComputeIb, Pm4ValidationError> {
    if words.is_empty() {
        return Err(Pm4ValidationError::EmptyIb);
    }
    if !words.len().is_multiple_of(POLARIS_COMPUTE_IB_ALIGN_DWORDS) {
        return Err(Pm4ValidationError::UnalignedIbLength {
            dwords: words.len(),
            required_align_dwords: POLARIS_COMPUTE_IB_ALIGN_DWORDS,
        });
    }

    let mut idx = 0usize;
    let mut packet_count = 0usize;
    let mut pad_nop_count = 0usize;
    let mut has_pre_cache_sync = false;
    let mut has_post_cache_sync = false;
    let mut has_cs_partial_flush = false;
    let mut dispatch_count = 0usize;

    let mut pgm_lo: Option<u32> = None;
    let mut pgm_hi: Option<u32> = None;
    let mut pgm_rsrc1: Option<u32> = None;
    let mut pgm_rsrc2: Option<u32> = None;
    let mut tmpring_size: u32 = 0;
    let mut block_dim = [0u32; 3];
    let mut grid_dim = [0u32; 3];
    let mut dispatch_initiator = 0u32;
    let mut user_sgpr_mask: u16 = 0;
    let mut static_cu_masks = [0u32; 4];

    while idx < words.len() {
        let hdr = words[idx];
        if hdr == PM4_NOP_PAD_DWORD {
            pad_nop_count += 1;
            idx += 1;
            continue;
        }

        let pkt_type = hdr >> 30;
        if pkt_type != PACKET_TYPE3 {
            return Err(Pm4ValidationError::InvalidPacketType {
                offset: idx,
                word: hdr,
            });
        }

        let count_minus_1 = ((hdr >> 16) & 0x3FFF) as usize;
        let opcode = ((hdr >> 8) & 0xFF) as u8;
        let payload_len = count_minus_1 + 1;
        let total_len = payload_len + 1;

        if idx + total_len > words.len() {
            return Err(Pm4ValidationError::TruncatedPacket {
                offset: idx,
                opcode,
                needed_dwords: total_len,
                remaining_dwords: words.len() - idx,
            });
        }

        let payload = &words[idx + 1..idx + total_len];
        packet_count += 1;

        match opcode {
            PACKET3_NOP => {}
            PACKET3_ACQUIRE_MEM => {
                if payload_len != 6 {
                    return Err(Pm4ValidationError::InvalidPacketPayloadLength {
                        offset: idx,
                        opcode,
                        expected: 6,
                        actual: payload_len,
                    });
                }
                if payload[0] == 0 {
                    return Err(Pm4ValidationError::InvalidAcquireMemMask { offset: idx });
                }
                if dispatch_count == 0 {
                    has_pre_cache_sync = true;
                } else if has_cs_partial_flush {
                    has_post_cache_sync = true;
                }
            }
            PACKET3_SET_SH_REG => {
                if payload_len < 2 {
                    return Err(Pm4ValidationError::InvalidPacketPayloadLength {
                        offset: idx,
                        opcode,
                        expected: 2,
                        actual: payload_len,
                    });
                }
                let reg_rel = payload[0];
                let reg_base = SET_SH_REG_START.saturating_add(reg_rel);
                let values = &payload[1..];
                if !(SET_SH_REG_START..SET_SH_REG_END).contains(&reg_base)
                    || reg_base.saturating_add(values.len() as u32) > SET_SH_REG_END
                {
                    return Err(Pm4ValidationError::ShRegOutOfRange {
                        offset: idx,
                        reg_offset: reg_base,
                        count: values.len(),
                    });
                }
                for (i, &val) in values.iter().enumerate() {
                    let reg = reg_base + i as u32;
                    match reg {
                        MM_COMPUTE_NUM_THREAD_X => block_dim[0] = val,
                        MM_COMPUTE_NUM_THREAD_Y => block_dim[1] = val,
                        MM_COMPUTE_NUM_THREAD_Z => block_dim[2] = val,
                        MM_COMPUTE_PGM_LO => pgm_lo = Some(val),
                        MM_COMPUTE_PGM_HI => pgm_hi = Some(val),
                        MM_COMPUTE_PGM_RSRC1 => pgm_rsrc1 = Some(val),
                        MM_COMPUTE_PGM_RSRC2 => pgm_rsrc2 = Some(val),
                        MM_COMPUTE_TMPRING_SIZE => tmpring_size = val,
                        MM_COMPUTE_STATIC_THREAD_MGMT_SE0 => static_cu_masks[0] = val,
                        MM_COMPUTE_STATIC_THREAD_MGMT_SE1 => static_cu_masks[1] = val,
                        MM_COMPUTE_STATIC_THREAD_MGMT_SE2 => static_cu_masks[2] = val,
                        MM_COMPUTE_STATIC_THREAD_MGMT_SE3 => static_cu_masks[3] = val,
                        r if (MM_COMPUTE_USER_DATA_0..MM_COMPUTE_USER_DATA_0 + 16).contains(&r) => {
                            let sgpr_idx = r - MM_COMPUTE_USER_DATA_0;
                            user_sgpr_mask |= 1u16 << sgpr_idx;
                        }
                        _ => {}
                    }
                }
            }
            PACKET3_DISPATCH_DIRECT => {
                if payload_len != 4 {
                    return Err(Pm4ValidationError::InvalidPacketPayloadLength {
                        offset: idx,
                        opcode,
                        expected: 4,
                        actual: payload_len,
                    });
                }
                let dim = [payload[0], payload[1], payload[2]];
                let init = payload[3];
                if dim[0] == 0 || dim[1] == 0 || dim[2] == 0 {
                    return Err(Pm4ValidationError::InvalidDispatchDimensions { offset: idx, dim });
                }
                if (init & COMPUTE_SHADER_EN) == 0 {
                    return Err(Pm4ValidationError::MissingDispatchShaderEnable {
                        offset: idx,
                        initiator: init,
                    });
                }
                grid_dim = dim;
                dispatch_initiator = init;
                dispatch_count += 1;
            }
            PACKET3_EVENT_WRITE => {
                if payload_len != 1 {
                    return Err(Pm4ValidationError::InvalidPacketPayloadLength {
                        offset: idx,
                        opcode,
                        expected: 1,
                        actual: payload_len,
                    });
                }
                if dispatch_count > 0 && payload[0] == EVENT_WRITE_CS_PARTIAL_FLUSH {
                    has_cs_partial_flush = true;
                }
            }
            PACKET3_INDIRECT_BUFFER => {
                if payload_len != 3 {
                    return Err(Pm4ValidationError::InvalidPacketPayloadLength {
                        offset: idx,
                        opcode,
                        expected: 3,
                        actual: payload_len,
                    });
                }
            }
            other => {
                return Err(Pm4ValidationError::UnsupportedOpcode {
                    offset: idx,
                    opcode: other,
                });
            }
        }

        idx += total_len;
    }

    if !has_pre_cache_sync {
        return Err(Pm4ValidationError::MissingPreCacheSync);
    }
    if dispatch_count == 0 {
        return Err(Pm4ValidationError::MissingDispatchDirect);
    }
    if !has_cs_partial_flush {
        return Err(Pm4ValidationError::MissingCsPartialFlush);
    }
    if !has_post_cache_sync {
        return Err(Pm4ValidationError::MissingPostCacheSync);
    }

    if PolarisHal::wavefronts_per_block(block_dim[0], block_dim[1], block_dim[2]).is_err() {
        return Err(Pm4ValidationError::InvalidBlockDimensions { dim: block_dim });
    }

    let (Some(lo), Some(hi)) = (pgm_lo, pgm_hi) else {
        return Err(Pm4ValidationError::MissingShaderProgramAddress);
    };
    let shifted_va = ((hi as u64) << 32) | (lo as u64);
    let code_va = shifted_va << 8;
    let max_va = 1u64 << POLARIS_MAX_VA_BITS;
    if code_va == 0 || code_va >= max_va {
        return Err(Pm4ValidationError::ShaderAddressOutOfRange { code_va });
    }

    let (Some(rsrc1), Some(rsrc2)) = (pgm_rsrc1, pgm_rsrc2) else {
        return Err(Pm4ValidationError::MissingPgmRsrc);
    };

    let declared_user_sgprs = (rsrc2 >> 1) & 0x1F;
    let written_user_sgprs = user_sgpr_mask.count_ones();
    let expected_mask = if declared_user_sgprs >= 16 {
        u16::MAX
    } else {
        (1u16 << declared_user_sgprs) - 1
    };
    if (user_sgpr_mask & expected_mask) != expected_mask || written_user_sgprs < declared_user_sgprs
    {
        return Err(Pm4ValidationError::UserSgprCountMismatch {
            declared_in_rsrc2: declared_user_sgprs,
            written_user_sgprs,
        });
    }

    let lds_granules =
        (rsrc2 & COMPUTE_PGM_RSRC2_LDS_SIZE_MASK) >> COMPUTE_PGM_RSRC2_LDS_SIZE_SHIFT;
    if lds_granules > POLARIS_MAX_LDS_GRANULES {
        return Err(Pm4ValidationError::LdsSizeExceeded {
            granules: lds_granules,
            max_granules: POLARIS_MAX_LDS_GRANULES,
        });
    }

    let scratch_en = (rsrc2 & 1) != 0;
    if scratch_en && tmpring_size == 0 {
        return Err(Pm4ValidationError::ScratchEnabledWithoutTmpring);
    }

    Ok(DecodedComputeIb {
        total_dwords: words.len(),
        packet_count,
        pad_nop_count,
        has_pre_cache_sync,
        has_post_cache_sync,
        has_cs_partial_flush,
        dispatch_count,
        code_va,
        pgm_rsrc1: rsrc1,
        pgm_rsrc2: rsrc2,
        tmpring_size,
        block_dim,
        grid_dim,
        dispatch_initiator,
        declared_user_sgprs,
        written_user_sgprs,
        lds_bytes: lds_granules * POLARIS_LDS_GRANULE_BYTES,
        static_cu_masks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pm4::{ComputeDispatchDesc, Pm4Builder};
    use amdrive_core::GpuVa;

    fn build_valid_ib(rsrc2: u32, user_sgprs: &[u32], lds: u32) -> ([u32; 128], usize) {
        let mut storage = [0u32; 128];
        let mut pm4 = Pm4Builder::new(&mut storage);
        pm4.emit_compute_dispatch_ib(&ComputeDispatchDesc {
            code_va: GpuVa::new(0x0001_0000_0100),
            pgm_rsrc1: 0x00af_0081,
            pgm_rsrc2: rsrc2,
            total_lds_bytes: lds,
            user_sgprs,
            grid_dim: [1024, 1, 1],
            block_dim: [64, 1, 1],
        })
        .expect("emit valid IB");
        let len = pm4.len();
        (storage, len)
    }

    #[test]
    fn validates_well_formed_polaris_compute_dispatch_ib() {
        let user_sgprs = [0u32; 14];
        let (buf, len) = build_valid_ib(0x0000_139c, &user_sgprs, 1024);
        let decoded = validate_polaris_compute_ib(&buf[..len]).expect("must validate");
        assert_eq!(decoded.total_dwords, len);
        assert!(decoded.has_pre_cache_sync);
        assert!(decoded.has_cs_partial_flush);
        assert!(decoded.has_post_cache_sync);
        assert_eq!(decoded.dispatch_count, 1);
        assert_eq!(decoded.code_va, 0x0001_0000_0100);
        assert_eq!(decoded.block_dim, [64, 1, 1]);
        assert_eq!(decoded.grid_dim, [1024, 1, 1]);
        assert_eq!(decoded.declared_user_sgprs, 14);
        assert_eq!(decoded.written_user_sgprs, 14);
        assert_eq!(decoded.lds_bytes, 1024);
        assert_eq!(decoded.static_cu_masks, [0xFFFF_FFFF; 4]);
    }

    #[test]
    fn rejects_unaligned_ib_length() {
        let words = [PM4_NOP_PAD_DWORD; 7];
        assert_eq!(
            validate_polaris_compute_ib(&words),
            Err(Pm4ValidationError::UnalignedIbLength {
                dwords: 7,
                required_align_dwords: 8,
            })
        );
    }

    #[test]
    fn rejects_mismatched_user_sgpr_count() {
        // RSRC2 declares 14 user SGPRs, only 8 provided.
        let user_sgprs = [0u32; 8];
        let (buf, len) = build_valid_ib(0x0000_139c, &user_sgprs, 0);
        assert_eq!(
            validate_polaris_compute_ib(&buf[..len]),
            Err(Pm4ValidationError::UserSgprCountMismatch {
                declared_in_rsrc2: 14,
                written_user_sgprs: 8,
            })
        );
    }

    #[test]
    fn rejects_scratch_enabled_without_tmpring_size() {
        // Bit 0 set = SCRATCH_EN = 1, while TMPRING_SIZE is 0.
        let user_sgprs = [0u32; 14];
        let (buf, len) = build_valid_ib(0x0000_139d, &user_sgprs, 0);
        assert_eq!(
            validate_polaris_compute_ib(&buf[..len]),
            Err(Pm4ValidationError::ScratchEnabledWithoutTmpring)
        );
    }

    #[test]
    fn rejects_missing_cs_partial_flush() {
        let user_sgprs = [0u32; 14];
        let (mut buf, len) = build_valid_ib(0x0000_139c, &user_sgprs, 0);
        // Replace EVENT_WRITE(CS_PARTIAL_FLUSH) with two NOP pad words.
        for i in 0..len - 1 {
            if buf[i] == 0xC000_4600 && buf[i + 1] == EVENT_WRITE_CS_PARTIAL_FLUSH {
                buf[i] = PM4_NOP_PAD_DWORD;
                buf[i + 1] = PM4_NOP_PAD_DWORD;
            }
        }
        assert_eq!(
            validate_polaris_compute_ib(&buf[..len]),
            Err(Pm4ValidationError::MissingCsPartialFlush)
        );
    }

    #[test]
    fn rejects_lds_exceeding_64kib_polaris_limit() {
        let user_sgprs = [0u32; 14];
        // 129 granules = 66,048 bytes > 65,536 bytes Polaris CU limit
        let bad_rsrc2 = 0x0000_139c | (129 << COMPUTE_PGM_RSRC2_LDS_SIZE_SHIFT);
        let (buf, len) = build_valid_ib(bad_rsrc2, &user_sgprs, 0);
        assert_eq!(
            validate_polaris_compute_ib(&buf[..len]),
            Err(Pm4ValidationError::LdsSizeExceeded {
                granules: 129,
                max_granules: 128,
            })
        );
    }
}
