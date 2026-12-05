//! Pure-Rust, zero-`unsafe` NVIDIA CUDA Fatbinary (`0xBA55ED50`) parser & LZ4 block decompressor.
//!
//! Verified container layout against `vosen/ZLUDA@eb89ae3b` (`zluda_dark_api`) and NVIDIA CUDA ABI:
//! - Outer `FatbinHeader` (16 bytes): `magic = 0xBA55_ED50`, `version: u16`, `header_size: u16`, `fat_size: u64`.
//! - Per-entry `FatbinEntryHeader` (>= 64 bytes):
//!   - `0..2`: `kind: u16` (`1 = PTX`, `2 = ELF/CUBIN`)
//!   - `4..8`: `entry_header_size: u32`
//!   - `8..16`: `padded_payload_size: u64`
//!   - `16..20`: `compressed_payload_size: u32`
//!   - `28..32`: `arch: u32` (SM version)
//!   - `40..48`: `flags: u64` (`0x2000 = LZ4`, `0x4000 = ZSTD`, `0x1000 = ZLIB`)
//!   - `56..64`: `uncompressed_payload_size: u64`
//!
//! Policy:
//! - Multi-entry containers containing CUBIN + PTX skip CUBIN entries and extract PTX.
//! - Uncompressed, LZ4-compressed, and ZSTD-compressed PTX entries are extracted/decompressed natively.
//! - CUBIN-only containers return `FatbinError::CubinOnlyNoPtx` (`CUDA_ERROR_NO_BINARY_FOR_GPU`).
//! - ZLIB-compressed PTX returns `FatbinError::UnsupportedCompression("zlib")`.

use crate::zstd_dec::decompress_zstd;

pub const FATBIN_MAGIC: u32 = 0xBA55_ED50;
pub const FATBIN_KIND_PTX: u16 = 1;
pub const FATBIN_KIND_ELF: u16 = 2;

pub const FATBIN_FLAG_ZLIB: u64 = 0x1000;
pub const FATBIN_FLAG_LZ4: u64 = 0x2000;
pub const FATBIN_FLAG_ZSTD: u64 = 0x4000;

const MAX_FATBIN_BYTES: usize = 128 * 1024 * 1024;
const MAX_DECOMPRESSED_PTX_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FatbinError {
    NotFatbin,
    InvalidContainer(&'static str),
    CubinOnlyNoPtx,
    UnsupportedCompression(&'static str),
}

impl std::fmt::Display for FatbinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFatbin => write!(
                f,
                "buffer does not begin with NVIDIA fatbin magic 0xBA55ED50"
            ),
            Self::InvalidContainer(m) => write!(f, "invalid fatbinary container: {m}"),
            Self::CubinOnlyNoPtx => write!(
                f,
                "fatbinary contains only SASS/CUBIN binaries and no PTX for AMD gfx803"
            ),
            Self::UnsupportedCompression(alg) => {
                write!(f, "fatbinary PTX compression `{alg}` is not yet supported")
            }
        }
    }
}

/// Inspects a 16-byte prefix to determine total fatbinary byte length (`header_size + fat_size`).
pub fn fatbin_total_size(prefix16: &[u8]) -> Result<usize, FatbinError> {
    if prefix16.len() < 16 {
        return Err(FatbinError::InvalidContainer("truncated 16-byte header"));
    }
    let magic = u32::from_le_bytes([prefix16[0], prefix16[1], prefix16[2], prefix16[3]]);
    if magic != FATBIN_MAGIC {
        return Err(FatbinError::NotFatbin);
    }
    let hdr_size = usize::from(u16::from_le_bytes([prefix16[6], prefix16[7]]));
    let fat_size = u64::from_le_bytes([
        prefix16[8],
        prefix16[9],
        prefix16[10],
        prefix16[11],
        prefix16[12],
        prefix16[13],
        prefix16[14],
        prefix16[15],
    ]) as usize;
    let total = hdr_size.saturating_add(fat_size);
    if hdr_size < 16 || total > MAX_FATBIN_BYTES {
        return Err(FatbinError::InvalidContainer(
            "out-of-range header/fat size",
        ));
    }
    Ok(total)
}

/// Decompresses a raw LZ4 block (`src`) up to `expected_uncompressed` bytes (RFC / Yann Collet LZ4 Block Format).
pub fn lz4_decompress_block(
    src: &[u8],
    expected_uncompressed: usize,
) -> Result<Vec<u8>, FatbinError> {
    if expected_uncompressed > MAX_DECOMPRESSED_PTX_BYTES {
        return Err(FatbinError::InvalidContainer(
            "decompressed PTX exceeds limit",
        ));
    }
    let mut dst = Vec::with_capacity(expected_uncompressed);
    let mut ip = 0usize;

    while ip < src.len() {
        let token = src[ip];
        ip += 1;

        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            loop {
                let Some(&b) = src.get(ip) else {
                    return Err(FatbinError::InvalidContainer(
                        "truncated LZ4 literal length",
                    ));
                };
                ip += 1;
                lit_len = lit_len.saturating_add(usize::from(b));
                if b != 255 {
                    break;
                }
            }
        }
        if ip.saturating_add(lit_len) > src.len() {
            return Err(FatbinError::InvalidContainer("truncated LZ4 literals"));
        }
        if dst.len().saturating_add(lit_len) > MAX_DECOMPRESSED_PTX_BYTES {
            return Err(FatbinError::InvalidContainer("LZ4 output overflow"));
        }
        dst.extend_from_slice(&src[ip..ip + lit_len]);
        ip += lit_len;

        if ip >= src.len() {
            break;
        }
        if ip + 2 > src.len() {
            return Err(FatbinError::InvalidContainer("truncated LZ4 match offset"));
        }
        let offset = usize::from(u16::from_le_bytes([src[ip], src[ip + 1]]));
        ip += 2;
        if offset == 0 || offset > dst.len() {
            return Err(FatbinError::InvalidContainer("invalid LZ4 match offset"));
        }

        let mut match_len = usize::from(token & 0x0F) + 4;
        if (token & 0x0F) == 15 {
            loop {
                let Some(&b) = src.get(ip) else {
                    return Err(FatbinError::InvalidContainer("truncated LZ4 match length"));
                };
                ip += 1;
                match_len = match_len.saturating_add(usize::from(b));
                if b != 255 {
                    break;
                }
            }
        }
        if dst.len().saturating_add(match_len) > MAX_DECOMPRESSED_PTX_BYTES {
            return Err(FatbinError::InvalidContainer("LZ4 match output overflow"));
        }
        // Byte-by-byte copy handles overlapping RLE matches (`offset < match_len`) safely.
        for _ in 0..match_len {
            let idx = dst.len() - offset;
            let byte = dst[idx];
            dst.push(byte);
        }
    }

    if expected_uncompressed > 0 && dst.len() != expected_uncompressed {
        return Err(FatbinError::InvalidContainer(
            "LZ4 decompressed size does not match fatbin header",
        ));
    }
    Ok(dst)
}

/// Minimal valid LZ4 block compressor (hash-matched + literal runs) for packaging
/// real spec-compliant LZ4-compressed NVIDIA fatbinaries in tests and tooling.
pub fn lz4_compress_block(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(input.len() + 16);
    let mut anchor = 0usize;
    let mut ip = 0usize;
    let mut table = [usize::MAX; 4096];

    let hash4 = |s: &[u8], pos: usize| -> usize {
        let v = u32::from_le_bytes([s[pos], s[pos + 1], s[pos + 2], s[pos + 3]]);
        ((v.wrapping_mul(2_654_435_761)) >> 20) as usize & 0xFFF
    };

    let emit_len = |out: &mut Vec<u8>, mut rem: usize| {
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    };

    // Keep last 5 bytes as literals per LZ4 block format requirement.
    let mflimit = input.len().saturating_sub(12);
    while ip < mflimit {
        let h = hash4(input, ip);
        let cand = table[h];
        table[h] = ip;
        if cand != usize::MAX
            && ip > cand
            && ip - cand <= 65535
            && input[cand..cand + 4] == input[ip..ip + 4]
        {
            let mut mlen = 4usize;
            let max_m = input.len().saturating_sub(5) - ip;
            while mlen < max_m && input[cand + mlen] == input[ip + mlen] {
                mlen += 1;
            }
            let lit_len = ip - anchor;
            let lit_nib = lit_len.min(15) as u8;
            let m_extra = mlen - 4;
            let m_nib = m_extra.min(15) as u8;
            out.push((lit_nib << 4) | m_nib);
            if lit_len >= 15 {
                emit_len(&mut out, lit_len - 15);
            }
            out.extend_from_slice(&input[anchor..ip]);
            let off = (ip - cand) as u16;
            out.extend_from_slice(&off.to_le_bytes());
            if m_extra >= 15 {
                emit_len(&mut out, m_extra - 15);
            }
            ip += mlen;
            anchor = ip;
        } else {
            ip += 1;
        }
    }

    // Trailing literals sequence
    let lit_len = input.len() - anchor;
    let lit_nib = lit_len.min(15) as u8;
    out.push(lit_nib << 4);
    if lit_len >= 15 {
        emit_len(&mut out, lit_len - 15);
    }
    out.extend_from_slice(&input[anchor..]);
    out
}

/// Builds a spec-compliant NVIDIA `0xBA55ED50` fatbinary container with an optional
/// leading CUBIN stub and either uncompressed or LZ4-compressed PTX entry.
pub fn build_fatbin_container(
    ptx_text: &str,
    compress_lz4: bool,
    include_cubin_entry: bool,
) -> Vec<u8> {
    let mut entries = Vec::new();
    if include_cubin_entry {
        let fake_elf = b"\x7fELF\x02\x01\x01\x00";
        let mut ehdr = [0u8; 64];
        ehdr[0..2].copy_from_slice(&FATBIN_KIND_ELF.to_le_bytes());
        ehdr[2..4].copy_from_slice(&0x0101u16.to_le_bytes());
        ehdr[4..8].copy_from_slice(&64u32.to_le_bytes());
        ehdr[8..16].copy_from_slice(&(fake_elf.len() as u64).to_le_bytes());
        ehdr[28..32].copy_from_slice(&61u32.to_le_bytes());
        entries.extend_from_slice(&ehdr);
        entries.extend_from_slice(fake_elf);
    }

    let raw_ptx = ptx_text.as_bytes();
    let (payload, flags, comp_size, uncomp_size) = if compress_lz4 {
        let c = lz4_compress_block(raw_ptx);
        let c_len = c.len() as u32;
        (c, FATBIN_FLAG_LZ4, c_len, raw_ptx.len() as u64)
    } else {
        (raw_ptx.to_vec(), 0u64, 0u32, 0u64)
    };
    let padded_len = (payload.len() + 7) & !7;
    let mut phdr = [0u8; 64];
    phdr[0..2].copy_from_slice(&FATBIN_KIND_PTX.to_le_bytes());
    phdr[2..4].copy_from_slice(&0x0101u16.to_le_bytes());
    phdr[4..8].copy_from_slice(&64u32.to_le_bytes());
    phdr[8..16].copy_from_slice(&(padded_len as u64).to_le_bytes());
    phdr[16..20].copy_from_slice(&comp_size.to_le_bytes());
    phdr[28..32].copy_from_slice(&61u32.to_le_bytes());
    phdr[40..48].copy_from_slice(&flags.to_le_bytes());
    phdr[56..64].copy_from_slice(&uncomp_size.to_le_bytes());
    entries.extend_from_slice(&phdr);
    entries.extend_from_slice(&payload);
    entries.resize(entries.len() + (padded_len - payload.len()), 0);

    let mut out = Vec::with_capacity(16 + entries.len());
    out.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    out.extend_from_slice(&entries);
    out
}

/// Extracts PTX UTF-8 source text from an NVIDIA `0xBA55ED50` fatbinary container.
///
/// Supports uncompressed PTX and LZ4-compressed PTX (`flags & 0x2000`), skips CUBIN/ELF entries
/// in multi-entry containers, prefers `arch == 61` (`sm_61`, else highest `arch <= 61`, else
/// lowest `arch > 61`), rejects CUBIN-only containers cleanly with `CubinOnlyNoPtx`,
/// and rejects ZSTD/ZLIB compression cleanly with `UnsupportedCompression`.
pub fn extract_ptx_from_fatbin(bytes: &[u8]) -> Result<String, FatbinError> {
    let total_size = fatbin_total_size(bytes)?;
    if bytes.len() < total_size {
        return Err(FatbinError::InvalidContainer(
            "fatbin shorter than header fat_size",
        ));
    }
    let hdr_size = usize::from(u16::from_le_bytes([bytes[6], bytes[7]]));
    let mut pos = hdr_size;
    let mut saw_unsupported_comp: Option<&'static str> = None;

    struct PtxCandidate {
        arch: u32,
        payload_start: usize,
        payload_end: usize,
        padded_payload_size: usize,
        compressed_size: usize,
        flags: u64,
        uncompressed_size: usize,
    }
    let mut candidates: Vec<PtxCandidate> = Vec::new();

    while pos + 64 <= total_size {
        let kind = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
        let entry_hdr_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let padded_payload_size = u64::from_le_bytes([
            bytes[pos + 8],
            bytes[pos + 9],
            bytes[pos + 10],
            bytes[pos + 11],
            bytes[pos + 12],
            bytes[pos + 13],
            bytes[pos + 14],
            bytes[pos + 15],
        ]) as usize;
        let compressed_size = u32::from_le_bytes([
            bytes[pos + 16],
            bytes[pos + 17],
            bytes[pos + 18],
            bytes[pos + 19],
        ]) as usize;
        let arch = u32::from_le_bytes([
            bytes[pos + 28],
            bytes[pos + 29],
            bytes[pos + 30],
            bytes[pos + 31],
        ]);
        let flags = u64::from_le_bytes([
            bytes[pos + 40],
            bytes[pos + 41],
            bytes[pos + 42],
            bytes[pos + 43],
            bytes[pos + 44],
            bytes[pos + 45],
            bytes[pos + 46],
            bytes[pos + 47],
        ]);
        let uncompressed_size = u64::from_le_bytes([
            bytes[pos + 56],
            bytes[pos + 57],
            bytes[pos + 58],
            bytes[pos + 59],
            bytes[pos + 60],
            bytes[pos + 61],
            bytes[pos + 62],
            bytes[pos + 63],
        ]) as usize;

        if entry_hdr_size < 16 {
            break;
        }
        let payload_start = pos.saturating_add(entry_hdr_size);
        let payload_end = payload_start.saturating_add(padded_payload_size);
        if payload_end > total_size {
            return Err(FatbinError::InvalidContainer("entry exceeds fatbin bounds"));
        }

        if kind == FATBIN_KIND_PTX {
            if (flags & FATBIN_FLAG_ZLIB) != 0 {
                saw_unsupported_comp = Some("zlib");
            } else {
                candidates.push(PtxCandidate {
                    arch,
                    payload_start,
                    payload_end,
                    padded_payload_size,
                    compressed_size,
                    flags,
                    uncompressed_size,
                });
            }
        }

        pos = payload_end;
    }

    // Prefer exact sm_61 (Pascal), then highest arch <= 61, then lowest arch > 61.
    let best = candidates.into_iter().min_by_key(|c| {
        if c.arch == 61 {
            (0u8, 0u32)
        } else if c.arch < 61 {
            (1u8, 61 - c.arch)
        } else {
            (2u8, c.arch - 61)
        }
    });

    if let Some(c) = best {
        if (c.flags & FATBIN_FLAG_ZSTD) != 0 {
            let comp_len = if c.compressed_size > 0 && c.compressed_size <= c.padded_payload_size {
                c.compressed_size
            } else {
                c.padded_payload_size
            };
            let max_out = if c.uncompressed_size > 0 {
                c.uncompressed_size.max(64)
            } else {
                MAX_DECOMPRESSED_PTX_BYTES
            };
            let decompressed =
                decompress_zstd(&bytes[c.payload_start..c.payload_start + comp_len], max_out)
                    .map_err(|_| FatbinError::InvalidContainer("ZSTD PTX decompression failed"))?;
            let trimmed = match decompressed.iter().position(|&b| b == 0) {
                Some(nul) => &decompressed[..nul],
                None => &decompressed,
            };
            let text = std::str::from_utf8(trimmed).map_err(|_| {
                FatbinError::InvalidContainer("decompressed ZSTD PTX is not valid UTF-8")
            })?;
            return Ok(text.to_string());
        }
        if (c.flags & FATBIN_FLAG_LZ4) != 0 {
            let comp_len = if c.compressed_size > 0 && c.compressed_size <= c.padded_payload_size {
                c.compressed_size
            } else {
                c.padded_payload_size
            };
            let decompressed = lz4_decompress_block(
                &bytes[c.payload_start..c.payload_start + comp_len],
                c.uncompressed_size,
            )?;
            let trimmed = match decompressed.iter().position(|&b| b == 0) {
                Some(nul) => &decompressed[..nul],
                None => &decompressed,
            };
            let text = std::str::from_utf8(trimmed).map_err(|_| {
                FatbinError::InvalidContainer("decompressed PTX is not valid UTF-8")
            })?;
            return Ok(text.to_string());
        }
        let raw = &bytes[c.payload_start..c.payload_end];
        let trimmed = match raw.iter().position(|&b| b == 0) {
            Some(nul) => &raw[..nul],
            None => raw,
        };
        let text = std::str::from_utf8(trimmed)
            .map_err(|_| FatbinError::InvalidContainer("uncompressed PTX is not valid UTF-8"))?;
        return Ok(text.to_string());
    }

    if let Some(alg) = saw_unsupported_comp {
        Err(FatbinError::UnsupportedCompression(alg))
    } else {
        Err(FatbinError::CubinOnlyNoPtx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_PTX: &str =
        ".version 7.0\n.target sm_61\n.address_size 64\n.visible .entry k() { ret; }\n";

    #[test]
    fn roundtrips_lz4_compressed_multi_entry_fatbin() {
        let repeated = SAMPLE_PTX.repeat(8);
        let fatbin = build_fatbin_container(&repeated, true, true);
        let extracted = extract_ptx_from_fatbin(&fatbin).expect("extract LZ4 PTX");
        assert_eq!(extracted, repeated);
    }

    #[test]
    fn rejects_cubin_only_and_zstd_fatbins_honestly() {
        // CUBIN-only container -> CubinOnlyNoPtx
        let fake_elf = b"\x7fELF\x02\x01\x01\x00";
        let mut ehdr = [0u8; 64];
        ehdr[0..2].copy_from_slice(&FATBIN_KIND_ELF.to_le_bytes());
        ehdr[4..8].copy_from_slice(&64u32.to_le_bytes());
        ehdr[8..16].copy_from_slice(&(fake_elf.len() as u64).to_le_bytes());
        let mut cubin_only = Vec::new();
        cubin_only.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
        cubin_only.extend_from_slice(&1u16.to_le_bytes());
        cubin_only.extend_from_slice(&16u16.to_le_bytes());
        cubin_only.extend_from_slice(&((64 + fake_elf.len()) as u64).to_le_bytes());
        cubin_only.extend_from_slice(&ehdr);
        cubin_only.extend_from_slice(fake_elf);
        assert_eq!(
            extract_ptx_from_fatbin(&cubin_only),
            Err(FatbinError::CubinOnlyNoPtx)
        );

        // ZLIB-flagged PTX container -> UnsupportedCompression("zlib")
        let mut zlib_fb = build_fatbin_container(SAMPLE_PTX, false, false);
        zlib_fb[16 + 40..16 + 48].copy_from_slice(&FATBIN_FLAG_ZLIB.to_le_bytes());
        assert_eq!(
            extract_ptx_from_fatbin(&zlib_fb),
            Err(FatbinError::UnsupportedCompression("zlib"))
        );

        // Corrupt ZSTD-flagged PTX container -> InvalidContainer
        let mut bad_zstd_fb = build_fatbin_container(SAMPLE_PTX, false, false);
        bad_zstd_fb[16 + 40..16 + 48].copy_from_slice(&FATBIN_FLAG_ZSTD.to_le_bytes());
        assert_eq!(
            extract_ptx_from_fatbin(&bad_zstd_fb),
            Err(FatbinError::InvalidContainer(
                "ZSTD PTX decompression failed"
            ))
        );
    }

    #[test]
    fn prefers_sm61_ptx_over_sm50_and_sm80_in_multi_arch_fatbin() {
        let ptx_50 =
            ".version 7.0\n.target sm_50\n.address_size 64\n.visible .entry k50() { ret; }\n";
        let ptx_61 =
            ".version 7.0\n.target sm_61\n.address_size 64\n.visible .entry k61() { ret; }\n";
        let ptx_80 =
            ".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry k80() { ret; }\n";
        let mut entries = Vec::new();
        for (arch, ptx) in [(50u32, ptx_50), (61u32, ptx_61), (80u32, ptx_80)] {
            let raw = ptx.as_bytes();
            let padded_len = (raw.len() + 7) & !7;
            let mut phdr = [0u8; 64];
            phdr[0..2].copy_from_slice(&FATBIN_KIND_PTX.to_le_bytes());
            phdr[4..8].copy_from_slice(&64u32.to_le_bytes());
            phdr[8..16].copy_from_slice(&(padded_len as u64).to_le_bytes());
            phdr[28..32].copy_from_slice(&arch.to_le_bytes());
            entries.extend_from_slice(&phdr);
            entries.extend_from_slice(raw);
            entries.resize(entries.len() + (padded_len - raw.len()), 0);
        }
        let mut fatbin = Vec::new();
        fatbin.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
        fatbin.extend_from_slice(&1u16.to_le_bytes());
        fatbin.extend_from_slice(&16u16.to_le_bytes());
        fatbin.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        fatbin.extend_from_slice(&entries);
        assert_eq!(
            extract_ptx_from_fatbin(&fatbin).expect("extract sm_61 PTX"),
            ptx_61
        );
    }
}
