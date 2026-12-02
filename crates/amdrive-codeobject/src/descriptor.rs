//! 64-byte `amdhsa::kernel_descriptor_t` decoder and User SGPR packer.
//!
//! Verified exact byte offsets from `llvm/include/llvm/Support/AMDHSAKernelDescriptor.h`
//! (`commit 2158560ac7fe8ad97dd59ac845a3cc74da0be4d5`).

use amdrive_core::GpuVa;

pub const KERNEL_DESCRIPTOR_SIZE: usize = 64;

pub const KERNEL_CODE_PROP_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER: u16 = 1 << 0;
pub const KERNEL_CODE_PROP_ENABLE_SGPR_DISPATCH_PTR: u16 = 1 << 1;
pub const KERNEL_CODE_PROP_ENABLE_SGPR_QUEUE_PTR: u16 = 1 << 2;
pub const KERNEL_CODE_PROP_ENABLE_SGPR_KERNARG_SEGMENT_PTR: u16 = 1 << 3;
pub const KERNEL_CODE_PROP_ENABLE_SGPR_DISPATCH_ID: u16 = 1 << 4;
pub const KERNEL_CODE_PROP_ENABLE_SGPR_FLAT_SCRATCH_INIT: u16 = 1 << 5;
pub const KERNEL_CODE_PROP_ENABLE_SGPR_PRIVATE_SEGMENT_SIZE: u16 = 1 << 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelDescriptor {
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    pub kernel_code_entry_byte_offset: i64,
    pub compute_pgm_rsrc3: u32,
    pub compute_pgm_rsrc1: u32,
    pub compute_pgm_rsrc2: u32,
    pub kernel_code_properties: u16,
    pub kernarg_preload: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserSgprInputs {
    pub dispatch_ptr: GpuVa,
    pub queue_ptr: GpuVa,
    pub kernarg_ptr: GpuVa,
    pub dispatch_id: u64,
}

impl KernelDescriptor {
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < KERNEL_DESCRIPTOR_SIZE {
            return None;
        }
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let i64_at = |off: usize| -> i64 {
            i64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ])
        };
        let u16_at = |off: usize| -> u16 { u16::from_le_bytes([bytes[off], bytes[off + 1]]) };

        Some(Self {
            group_segment_fixed_size: u32_at(0),
            private_segment_fixed_size: u32_at(4),
            kernarg_size: u32_at(8),
            kernel_code_entry_byte_offset: i64_at(16),
            compute_pgm_rsrc3: u32_at(44),
            compute_pgm_rsrc1: u32_at(48),
            compute_pgm_rsrc2: u32_at(52),
            kernel_code_properties: u16_at(56),
            kernarg_preload: u16_at(58),
        })
    }

    /// Number of user SGPRs encoded in `COMPUTE_PGM_RSRC2[5:1]`.
    #[inline]
    pub const fn declared_user_sgpr_count(&self) -> u32 {
        (self.compute_pgm_rsrc2 >> 1) & 0x1f
    }

    /// Packs `COMPUTE_USER_DATA_0..N` in exact AMDHSA ABI order dictated by
    /// `kernel_code_properties` (`AMDGPUUsage.html` — Initial Kernel Execution State).
    pub fn pack_user_sgprs(&self, inputs: UserSgprInputs) -> Vec<u32> {
        let props = self.kernel_code_properties;
        let mut sgprs = Vec::with_capacity(16);

        if (props & KERNEL_CODE_PROP_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER) != 0 {
            sgprs.extend_from_slice(&[0, 0, 0, 0]);
        }
        if (props & KERNEL_CODE_PROP_ENABLE_SGPR_DISPATCH_PTR) != 0 {
            let v = inputs.dispatch_ptr.raw();
            sgprs.push(v as u32);
            sgprs.push((v >> 32) as u32);
        }
        if (props & KERNEL_CODE_PROP_ENABLE_SGPR_QUEUE_PTR) != 0 {
            let v = inputs.queue_ptr.raw();
            sgprs.push(v as u32);
            sgprs.push((v >> 32) as u32);
        }
        if (props & KERNEL_CODE_PROP_ENABLE_SGPR_KERNARG_SEGMENT_PTR) != 0 {
            let v = inputs.kernarg_ptr.raw();
            sgprs.push(v as u32);
            sgprs.push((v >> 32) as u32);
        }
        if (props & KERNEL_CODE_PROP_ENABLE_SGPR_DISPATCH_ID) != 0 {
            sgprs.push(inputs.dispatch_id as u32);
            sgprs.push((inputs.dispatch_id >> 32) as u32);
        }
        if (props & KERNEL_CODE_PROP_ENABLE_SGPR_FLAT_SCRATCH_INIT) != 0 {
            sgprs.extend_from_slice(&[0, 0]);
        }
        if (props & KERNEL_CODE_PROP_ENABLE_SGPR_PRIVATE_SEGMENT_SIZE) != 0 {
            sgprs.push(self.private_segment_fixed_size);
        }
        sgprs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_observed_llvm21_vector_add_kd_bytes() {
        let mut raw = [0u8; 64];
        raw[8..12].copy_from_slice(&288u32.to_le_bytes());
        raw[48..52].copy_from_slice(&0x00af_0081u32.to_le_bytes());
        raw[52..56].copy_from_slice(&0x0000_139cu32.to_le_bytes());
        raw[56..58].copy_from_slice(&0x003fu16.to_le_bytes());

        let kd = KernelDescriptor::parse(&raw).expect("parse kd");
        assert_eq!(kd.kernarg_size, 288);
        assert_eq!(kd.compute_pgm_rsrc1, 0x00af_0081);
        assert_eq!(kd.compute_pgm_rsrc2, 0x0000_139c);
        assert_eq!(kd.declared_user_sgpr_count(), 14);

        let sgprs = kd.pack_user_sgprs(UserSgprInputs {
            dispatch_ptr: GpuVa::new(0x0001_0000_2000),
            queue_ptr: GpuVa::NULL,
            kernarg_ptr: GpuVa::new(0x0001_0000_3000),
            dispatch_id: 7,
        });
        assert_eq!(sgprs.len(), 14);
        assert_eq!((sgprs[4], sgprs[5]), (0x0000_2000, 0x0000_0001));
        assert_eq!((sgprs[8], sgprs[9]), (0x0000_3000, 0x0000_0001));
        assert_eq!((sgprs[10], sgprs[11]), (7, 0));
    }
}
