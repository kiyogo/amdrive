//! AMDHSA Code Object v5/v6 kernel argument (`kernarg`) ABI layout and packer.
//!
//! Packs explicit CUDA kernel parameters with natural C/AMDHSA alignment AND
//! populates AMDHSA COv5/v6 hidden arguments (`hidden_block_count_{x,y,z}`,
//! `hidden_group_size_{x,y,z}`) after the explicit arguments.

use amdrive_ptx::PtxType;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernargField {
    pub name: String,
    pub ty: PtxType,
    pub offset: usize,
    pub size: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernargLayout {
    pub fields: Vec<KernargField>,
    pub explicit_size: usize,
    pub total_size: usize,
}

impl KernargLayout {
    /// Computes exact byte offsets for `params` matching LLVM AMDGPU `amdgpu_kernel`
    /// kernarg alignment rules, reserving at least `descriptor_kernarg_size` bytes
    /// (which covers AMDHSA COv5/v6 hidden arguments).
    pub fn from_params(params: &[(String, PtxType)], descriptor_kernarg_size: usize) -> Self {
        let mut fields = Vec::with_capacity(params.len());
        let mut cursor = 0usize;
        for (name, ty) in params {
            let size = (ty.bit_width() / 8).max(1) as usize;
            let align = size;
            cursor = (cursor + align - 1) & !(align - 1);
            fields.push(KernargField {
                name: name.clone(),
                ty: *ty,
                offset: cursor,
                size,
            });
            cursor += size;
        }
        let explicit_size = cursor;
        // Align hidden-arg block to 8 bytes per LLVM AMDGPU COv5/v6 ABI.
        let hidden_base = (explicit_size + 7) & !7;
        let total_size = descriptor_kernarg_size.max(hidden_base + 256);
        Self {
            fields,
            explicit_size,
            total_size,
        }
    }

    #[inline]
    pub fn hidden_args_base(&self) -> usize {
        (self.explicit_size + 7) & !7
    }
}

/// Builds a packed AMDHSA kernarg buffer from raw argument byte slices plus grid/block
/// dimensions for COv5/v6 hidden arguments (`hidden_block_count`, `hidden_group_size`).
pub fn build_kernarg_buffer(
    layout: &KernargLayout,
    arg_values: &[&[u8]],
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
) -> Result<Vec<u8>, String> {
    if arg_values.len() != layout.fields.len() {
        return Err(format!(
            "argument count mismatch: expected {}, got {}",
            layout.fields.len(),
            arg_values.len()
        ));
    }
    let mut buf = vec![0u8; layout.total_size];
    for (field, val) in layout.fields.iter().zip(arg_values.iter()) {
        if val.len() < field.size {
            return Err(format!(
                "argument `{}` too short: expected {} bytes, got {}",
                field.name,
                field.size,
                val.len()
            ));
        }
        buf[field.offset..field.offset + field.size].copy_from_slice(&val[..field.size]);
    }

    // Populate AMDHSA COv5/v6 hidden arguments (verified against LLVM 21 `.amdgpu_metadata`):
    // +0:  hidden_block_count_x (u32)
    // +4:  hidden_block_count_y (u32)
    // +8:  hidden_block_count_z (u32)
    // +12: hidden_group_size_x  (u16)
    // +14: hidden_group_size_y  (u16)
    // +16: hidden_group_size_z  (u16)
    let h = layout.hidden_args_base();
    if h + 18 <= buf.len() {
        buf[h..h + 4].copy_from_slice(&grid_dim[0].to_le_bytes());
        buf[h + 4..h + 8].copy_from_slice(&grid_dim[1].to_le_bytes());
        buf[h + 8..h + 12].copy_from_slice(&grid_dim[2].to_le_bytes());
        buf[h + 12..h + 14].copy_from_slice(&(block_dim[0] as u16).to_le_bytes());
        buf[h + 14..h + 16].copy_from_slice(&(block_dim[1] as u16).to_le_bytes());
        buf[h + 16..h + 18].copy_from_slice(&(block_dim[2] as u16).to_le_bytes());
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernarg_layout_matches_observed_llvm21_vector_add_offsets() {
        let params = vec![
            ("param_a".to_string(), PtxType::U64),
            ("param_b".to_string(), PtxType::U64),
            ("param_out".to_string(), PtxType::U64),
            ("param_n".to_string(), PtxType::U32),
        ];
        let layout = KernargLayout::from_params(&params, 288);
        assert_eq!(layout.fields[0].offset, 0);
        assert_eq!(layout.fields[1].offset, 8);
        assert_eq!(layout.fields[2].offset, 16);
        assert_eq!(layout.fields[3].offset, 24);
        assert_eq!(layout.hidden_args_base(), 32);
        assert_eq!(layout.total_size, 288);

        let a = 0x1000u64.to_le_bytes();
        let b = 0x2000u64.to_le_bytes();
        let out = 0x3000u64.to_le_bytes();
        let n = 65536u32.to_le_bytes();
        let buf = build_kernarg_buffer(&layout, &[&a, &b, &out, &n], [1024, 1, 1], [64, 1, 1])
            .expect("pack");
        assert_eq!(u64::from_le_bytes(buf[0..8].try_into().expect("8")), 0x1000);
        assert_eq!(
            u32::from_le_bytes(buf[24..28].try_into().expect("4")),
            65536
        );
        assert_eq!(u32::from_le_bytes(buf[32..36].try_into().expect("4")), 1024);
        assert_eq!(u16::from_le_bytes(buf[44..46].try_into().expect("2")), 64);
    }
}
