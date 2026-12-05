//! Pure-Rust, zero-`unsafe` RFC 8878 Zstandard (ZSTD) frame & block decompressor
//! for NVIDIA CUDA Fatbinary (`FATBIN_FLAG_ZSTD = 0x4000`) extraction.
//!
//! Supports:
//! - Standard Zstandard frames (`0xFD2FB528`) and Skippable frames (`0x184D2A50..=0x184D2A5F`).
//! - Raw, RLE, and Compressed blocks (1-stream & 4-stream Huffman literals, treeless reuse,
//!   FSE-encoded Huffman weight tables, predefined/RLE/FSE-compressed/repeat sequence tables,
//!   repeat offsets, and 32-bit XXH64 content checksum verification).

use std::convert::TryInto;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZstdError {
    UnexpectedEof,
    CorruptData(&'static str),
    Unsupported(&'static str),
    OutputLimitExceeded,
    ChecksumMismatch { expected: u32, actual: u32 },
}

impl std::fmt::Display for ZstdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnexpectedEof => write!(f, "unexpected end of zstd input"),
            Self::CorruptData(m) => write!(f, "corrupt zstd stream: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported zstd feature: {m}"),
            Self::OutputLimitExceeded => write!(f, "zstd output exceeds maximum size limit"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "zstd content checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
            ),
        }
    }
}

const ZSTD_MAGIC: u32 = 0xFD2F_B528;
const ZSTD_SKIPPABLE_MAGIC_MASK: u32 = 0xFFFF_FFF0;
const ZSTD_SKIPPABLE_MAGIC_BASE: u32 = 0x184D_2A50;
const MAX_BLOCK_SIZE: usize = 128 * 1024;
const DEFAULT_MAX_OUTPUT: usize = 64 * 1024 * 1024;

// RFC 8878 Appendix A predefined FSE normalized distributions.
const LL_DEFAULT_NORM: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];
const OF_DEFAULT_NORM: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];
const ML_DEFAULT_NORM: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

const LL_BASE_EXTRA: [(u32, u8); 36] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 0),
    (12, 0),
    (13, 0),
    (14, 0),
    (15, 0),
    (16, 1),
    (18, 1),
    (20, 1),
    (22, 1),
    (24, 2),
    (28, 2),
    (32, 3),
    (40, 3),
    (48, 4),
    (64, 6),
    (128, 7),
    (256, 8),
    (512, 9),
    (1024, 10),
    (2048, 11),
    (4096, 12),
    (8192, 13),
    (16384, 14),
    (32768, 15),
    (65536, 16),
];

const ML_BASE_EXTRA: [(u32, u8); 53] = [
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 0),
    (12, 0),
    (13, 0),
    (14, 0),
    (15, 0),
    (16, 0),
    (17, 0),
    (18, 0),
    (19, 0),
    (20, 0),
    (21, 0),
    (22, 0),
    (23, 0),
    (24, 0),
    (25, 0),
    (26, 0),
    (27, 0),
    (28, 0),
    (29, 0),
    (30, 0),
    (31, 0),
    (32, 0),
    (33, 0),
    (34, 0),
    (35, 1),
    (37, 1),
    (39, 1),
    (41, 1),
    (43, 2),
    (47, 2),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 5),
    (131, 7),
    (259, 8),
    (515, 9),
    (1027, 10),
    (2051, 11),
    (4099, 12),
    (8195, 13),
    (16387, 14),
    (32771, 15),
    (65539, 16),
];

/// XXH64 (Yann Collet) in pure safe Rust for ZSTD frame content checksum verification.
fn xxh64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    let round = |acc: u64, lane: u64| -> u64 {
        acc.wrapping_add(lane.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1)
    };
    let merge_round = |mut acc: u64, val: u64| -> u64 {
        let v = round(0, val);
        acc ^= v;
        acc = acc.wrapping_mul(P1).wrapping_add(P4);
        acc
    };

    let read64 = |b: &[u8]| -> u64 { u64::from_le_bytes(b[..8].try_into().unwrap_or([0; 8])) };
    let read32 =
        |b: &[u8]| -> u64 { u64::from(u32::from_le_bytes(b[..4].try_into().unwrap_or([0; 4]))) };

    let mut pos = 0usize;
    let mut h: u64;
    if data.len() >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);
        while pos + 32 <= data.len() {
            v1 = round(v1, read64(&data[pos..]));
            v2 = round(v2, read64(&data[pos + 8..]));
            v3 = round(v3, read64(&data[pos + 16..]));
            v4 = round(v4, read64(&data[pos + 24..]));
            pos += 32;
        }
        h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = merge_round(h, v1);
        h = merge_round(h, v2);
        h = merge_round(h, v3);
        h = merge_round(h, v4);
    } else {
        h = seed.wrapping_add(P5);
    }
    h = h.wrapping_add(data.len() as u64);

    while pos + 8 <= data.len() {
        let k1 = round(0, read64(&data[pos..]));
        h ^= k1;
        h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        pos += 8;
    }
    while pos + 4 <= data.len() {
        h ^= read32(&data[pos..]).wrapping_mul(P1);
        h = h.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        pos += 4;
    }
    while pos < data.len() {
        h ^= u64::from(data[pos]).wrapping_mul(P5);
        h = h.rotate_left(11).wrapping_mul(P1);
        pos += 1;
    }

    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^= h >> 32;
    h
}

/// Forward little-endian bitstream reader (used for FSE NCount table descriptions).
struct FwdBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> FwdBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn byte_len_consumed(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }

    fn peek(&self, n: u8) -> u64 {
        let byte_idx = self.bit_pos / 8;
        let bit_off = self.bit_pos % 8;
        let mut buf = [0u8; 8];
        let avail = self.data.len().saturating_sub(byte_idx).min(8);
        buf[..avail].copy_from_slice(&self.data[byte_idx..byte_idx + avail]);
        let val = u64::from_le_bytes(buf) >> bit_off;
        if n == 64 {
            val
        } else {
            val & ((1u64 << n) - 1)
        }
    }

    fn consume(&mut self, n: u8) -> Result<(), ZstdError> {
        let next = self.bit_pos + usize::from(n);
        if next > self.data.len() * 8 {
            return Err(ZstdError::CorruptData("FSE header overran input"));
        }
        self.bit_pos = next;
        Ok(())
    }

    fn read_bits(&mut self, n: u8) -> Result<u64, ZstdError> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.peek(n);
        self.consume(n)?;
        Ok(v)
    }
}

/// Backward little-endian bitstream reader (RFC 8878 §4.1.1 / §4.2.2).
struct BwdBitReader<'a> {
    data: &'a [u8],
    bit_container: u64,
    bits_consumed: u32,
    ptr: usize,
}

impl<'a> BwdBitReader<'a> {
    fn init(data: &'a [u8]) -> Result<Self, ZstdError> {
        if data.is_empty() {
            return Err(ZstdError::CorruptData("empty backward bitstream"));
        }
        let last = data[data.len() - 1];
        if last == 0 {
            return Err(ZstdError::CorruptData("missing sentinel bit in stream"));
        }
        let high_bit = 7 - last.leading_zeros();
        let bits_consumed = 8 - high_bit;
        let mut br = Self {
            data,
            bit_container: 0,
            bits_consumed: 0,
            ptr: data.len(),
        };
        if data.len() >= 8 {
            br.ptr = data.len() - 8;
            br.bit_container = u64::from_le_bytes(
                data[br.ptr..br.ptr + 8]
                    .try_into()
                    .map_err(|_| ZstdError::CorruptData("stream init slice"))?,
            );
            br.bits_consumed = bits_consumed;
        } else {
            br.ptr = 0;
            let mut buf = [0u8; 8];
            let skip = 8 - data.len();
            buf[skip..].copy_from_slice(data);
            br.bit_container = u64::from_le_bytes(buf);
            br.bits_consumed = bits_consumed + (skip as u32) * 8;
        }
        Ok(br)
    }

    fn reload(&mut self) -> bool {
        if self.bits_consumed > 64 {
            return false;
        }
        if self.ptr == 0 {
            return true;
        }
        let nb_bytes = (self.bits_consumed >> 3) as usize;
        if self.ptr >= nb_bytes {
            self.ptr -= nb_bytes;
            self.bits_consumed -= (nb_bytes as u32) * 8;
        } else {
            self.bits_consumed -= (self.ptr as u32) * 8;
            self.ptr = 0;
        }
        let mut buf = [0u8; 8];
        let avail = self.data.len().saturating_sub(self.ptr).min(8);
        buf[..avail].copy_from_slice(&self.data[self.ptr..self.ptr + avail]);
        self.bit_container = u64::from_le_bytes(buf);
        self.bits_consumed <= 64
    }

    #[inline]
    fn bits_remaining(&self) -> isize {
        (self.ptr as isize) * 8 + (64 - self.bits_consumed as isize)
    }

    #[inline]
    fn finished(&self) -> bool {
        self.ptr == 0 && self.bits_consumed == 64
    }

    #[inline]
    fn overflowed(&self) -> bool {
        self.ptr == 0 && self.bits_consumed > 64
    }

    #[inline]
    fn peek_bits(&self, n: u8) -> u32 {
        if n == 0 {
            return 0;
        }
        // RFC 8878 MSB-side read after stripping `bits_consumed` upper bits.
        if self.bits_consumed >= 64 {
            return 0;
        }
        let shifted = self.bit_container << self.bits_consumed;
        (shifted >> (64 - u32::from(n))) as u32
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> u32 {
        let v = self.peek_bits(n);
        self.bits_consumed += u32::from(n);
        v
    }

    #[inline]
    fn read_bits_checked(&mut self, n: u8) -> Result<u32, ZstdError> {
        let v = self.peek_bits(n);
        self.bits_consumed += u32::from(n);
        if !self.reload() && self.overflowed() {
            return Err(ZstdError::CorruptData("backward bitstream overread"));
        }
        Ok(v)
    }
}

#[derive(Clone, Copy, Debug)]
struct FseEntry {
    symbol: u8,
    nb_bits: u8,
    new_state: u16,
}

#[derive(Clone, Debug)]
struct FseTable {
    table_log: u8,
    entries: Vec<FseEntry>,
}

impl FseTable {
    fn from_norm(norm: &[i16], table_log: u8) -> Result<Self, ZstdError> {
        if !(1..=9).contains(&table_log) {
            return Err(ZstdError::CorruptData("invalid FSE accuracy log"));
        }
        let table_size = 1usize << table_log;
        let table_mask = table_size - 1;
        let step = (table_size >> 1) + (table_size >> 3) + 3;

        let mut sym_table = vec![0u8; table_size];
        let mut sym_occ = vec![0u16; norm.len()];
        let mut high_threshold = table_size;

        for (s, &n) in norm.iter().enumerate() {
            if n == -1 {
                if high_threshold == 0 {
                    return Err(ZstdError::CorruptData("FSE low-prob overflow"));
                }
                high_threshold -= 1;
                sym_table[high_threshold] = s as u8;
                sym_occ[s] = 1;
            } else if n > 0 {
                sym_occ[s] = n as u16;
            }
        }

        let mut pos = 0usize;
        for (s, &n) in norm.iter().enumerate() {
            if n <= 0 {
                continue;
            }
            for _ in 0..n {
                sym_table[pos] = s as u8;
                pos = (pos + step) & table_mask;
                while pos >= high_threshold {
                    pos = (pos + step) & table_mask;
                }
            }
        }
        if pos != 0 {
            return Err(ZstdError::CorruptData("FSE distribution sum != tableSize"));
        }

        let mut next_occ = sym_occ;
        let mut entries = Vec::with_capacity(table_size);
        for &sym in &sym_table {
            let occ = next_occ[usize::from(sym)];
            if occ == 0 {
                return Err(ZstdError::CorruptData("FSE zero occurrence in table"));
            }
            next_occ[usize::from(sym)] = occ + 1;
            let high_bit = 15 - occ.leading_zeros() as u8;
            let nb_bits = table_log.saturating_sub(high_bit);
            let new_state = ((usize::from(occ) << nb_bits) - table_size) as u16;
            entries.push(FseEntry {
                symbol: sym,
                nb_bits,
                new_state,
            });
        }

        Ok(Self { table_log, entries })
    }

    fn from_rle(sym: u8) -> Self {
        Self {
            table_log: 0,
            entries: vec![FseEntry {
                symbol: sym,
                nb_bits: 0,
                new_state: 0,
            }],
        }
    }

    fn read_ncount(src: &[u8], max_sym: usize, max_log: u8) -> Result<(Self, usize), ZstdError> {
        if src.is_empty() {
            return Err(ZstdError::CorruptData("empty FSE header"));
        }
        let mut fr = FwdBitReader::new(src);
        let table_log = (fr.read_bits(4)? as u8) + 5;
        if table_log > max_log {
            return Err(ZstdError::CorruptData("FSE accuracy log exceeds limit"));
        }
        let mut norm = Vec::with_capacity(max_sym + 1);
        let mut remaining: i32 = (1i32 << table_log) + 1;
        let mut threshold: i32 = 1i32 << table_log;
        let mut nb_bits: u8 = table_log + 1;
        let mut previous_is_0 = false;

        while remaining > 1 && norm.len() <= max_sym {
            if previous_is_0 {
                let mut n0 = norm.len();
                loop {
                    let rep = fr.read_bits(2)? as usize;
                    n0 += rep;
                    if n0 > max_sym + 1 {
                        return Err(ZstdError::CorruptData("FSE zero run exceeds max symbols"));
                    }
                    if rep != 3 {
                        break;
                    }
                }
                while norm.len() < n0 {
                    norm.push(0);
                }
                previous_is_0 = false;
                continue;
            }
            let max_val = (2 * threshold - 1) - remaining;
            let low_bits = nb_bits - 1;
            let low_mask = (1i32 << low_bits) - 1;
            let mut val = (fr.peek(low_bits) as i32) & low_mask;
            let consumed = if val < max_val {
                fr.consume(low_bits)?;
                val
            } else {
                val = fr.read_bits(nb_bits)? as i32;
                if val >= threshold {
                    val -= max_val;
                }
                val
            };
            let count = consumed - 1;
            if count == -1 {
                remaining -= 1;
            } else {
                remaining -= count;
            }
            if remaining < 1 {
                return Err(ZstdError::CorruptData("FSE NCount overran tableSize"));
            }
            norm.push(count as i16);
            previous_is_0 = count == 0;
            while remaining < threshold && nb_bits > 1 {
                nb_bits -= 1;
                threshold >>= 1;
            }
        }

        if remaining != 1 {
            return Err(ZstdError::CorruptData(
                "FSE NCount did not terminate with remaining == 1",
            ));
        }
        let table = Self::from_norm(&norm, table_log)?;
        Ok((table, fr.byte_len_consumed()))
    }
}

#[derive(Clone, Debug)]
struct HuffmanTable {
    max_bits: u8,
    syms: Vec<u8>,
    bits: Vec<u8>,
}

impl HuffmanTable {
    fn from_weights(weights: &[u8]) -> Result<Self, ZstdError> {
        if weights.is_empty() || weights.len() > 256 {
            return Err(ZstdError::CorruptData("invalid Huffman weights count"));
        }
        let mut total_weight = 0u32;
        for &w in weights {
            if w > 11 {
                return Err(ZstdError::CorruptData("Huffman weight exceeds 11"));
            }
            if w > 0 {
                total_weight += 1u32 << (w - 1);
            }
        }
        if total_weight == 0 {
            return Err(ZstdError::CorruptData("zero total Huffman weight"));
        }
        let log_tw = 31 - total_weight.leading_zeros();
        let next_pow2 = 1u32 << (log_tw + 1);
        let rem = next_pow2 - total_weight;
        if !rem.is_power_of_two() {
            return Err(ZstdError::CorruptData(
                "Huffman weight remainder not power of two",
            ));
        }
        let last_weight = (31 - rem.leading_zeros()) as u8 + 1;
        let max_bits = (log_tw + 1) as u8;
        if max_bits > 11 {
            return Err(ZstdError::CorruptData("Huffman maxBits > 11"));
        }

        let mut sym_bits = Vec::with_capacity(weights.len() + 1);
        for &w in weights {
            sym_bits.push(if w == 0 { 0 } else { max_bits + 1 - w });
        }
        sym_bits.push(max_bits + 1 - last_weight);

        let table_size = 1usize << max_bits;
        let mut syms = vec![0u8; table_size];
        let mut bits = vec![0u8; table_size];
        let mut pos = 0usize;
        for len in (1..=max_bits).rev() {
            let step = 1usize << (max_bits - len);
            for (sym, &sb) in sym_bits.iter().enumerate() {
                if sb == len {
                    if pos + step > table_size {
                        return Err(ZstdError::CorruptData("Huffman table overflow"));
                    }
                    for slot in pos..pos + step {
                        syms[slot] = sym as u8;
                        bits[slot] = len;
                    }
                    pos += step;
                }
            }
        }
        if pos != table_size {
            return Err(ZstdError::CorruptData("incomplete Huffman tree"));
        }
        Ok(Self {
            max_bits,
            syms,
            bits,
        })
    }

    fn decode_from_description(src: &[u8]) -> Result<(Self, usize), ZstdError> {
        if src.is_empty() {
            return Err(ZstdError::CorruptData("empty Huffman header"));
        }
        let hdr = src[0];
        if hdr < 128 {
            let fse_size = usize::from(hdr);
            if 1 + fse_size > src.len() {
                return Err(ZstdError::CorruptData("truncated FSE Huffman weights"));
            }
            let fse_slice = &src[1..1 + fse_size];
            let (fse_table, consumed) = FseTable::read_ncount(fse_slice, 12, 6)?;
            if consumed >= fse_slice.len() {
                return Err(ZstdError::CorruptData("missing FSE Huffman weight stream"));
            }
            let stream = &fse_slice[consumed..];
            let mut br = BwdBitReader::init(stream)?;
            let mask = (1usize << fse_table.table_log) - 1;
            let mut s1 = br.read_bits(fse_table.table_log) as usize & mask;
            let mut s2 = br.read_bits(fse_table.table_log) as usize & mask;
            if !br.reload() && br.overflowed() {
                return Err(ZstdError::CorruptData("truncated FSE weight stream init"));
            }
            let mut weights = Vec::with_capacity(255);
            loop {
                let e1 = fse_table.entries[s1];
                weights.push(e1.symbol);
                let b1 = br.read_bits(e1.nb_bits) as usize;
                s1 = (usize::from(e1.new_state) + b1) & mask;
                if !br.reload() || br.overflowed() {
                    weights.push(fse_table.entries[s2].symbol);
                    break;
                }
                let e2 = fse_table.entries[s2];
                weights.push(e2.symbol);
                let b2 = br.read_bits(e2.nb_bits) as usize;
                s2 = (usize::from(e2.new_state) + b2) & mask;
                if !br.reload() || br.overflowed() {
                    weights.push(fse_table.entries[s1].symbol);
                    break;
                }
                if weights.len() > 255 {
                    return Err(ZstdError::CorruptData("too many Huffman weights"));
                }
            }
            let table = Self::from_weights(&weights)?;
            Ok((table, 1 + fse_size))
        } else {
            let num_weights = usize::from(hdr - 127);
            let nbytes = num_weights.div_ceil(2);
            if 1 + nbytes > src.len() {
                return Err(ZstdError::CorruptData("truncated nibble Huffman weights"));
            }
            let mut weights = Vec::with_capacity(num_weights);
            for i in 0..num_weights {
                let b = src[1 + i / 2];
                weights.push(if i % 2 == 0 { b >> 4 } else { b & 0x0F });
            }
            let table = Self::from_weights(&weights)?;
            Ok((table, 1 + nbytes))
        }
    }

    fn decode_stream(
        &self,
        src: &[u8],
        expected_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), ZstdError> {
        let mut br = BwdBitReader::init(src)?;
        let table_mask = (1usize << self.max_bits) - 1;
        let start_out = out.len();
        out.reserve(expected_len);
        while out.len() - start_out < expected_len {
            if !br.reload() {
                return Err(ZstdError::CorruptData("Huffman stream reload failed"));
            }
            if br.bits_remaining() <= 0 {
                return Err(ZstdError::CorruptData("Huffman stream ended early"));
            }
            let idx = (br.peek_bits(self.max_bits) as usize) & table_mask;
            let sym = self.syms[idx];
            let nb = self.bits[idx];
            br.bits_consumed += u32::from(nb);
            out.push(sym);
        }
        if !br.reload() || !br.finished() {
            return Err(ZstdError::CorruptData(
                "Huffman stream trailing bits mismatch",
            ));
        }
        Ok(())
    }
}

struct FrameState {
    huffman: Option<HuffmanTable>,
    ll_table: Option<FseTable>,
    of_table: Option<FseTable>,
    ml_table: Option<FseTable>,
    rep: [u32; 3],
}

impl FrameState {
    fn new() -> Self {
        Self {
            huffman: None,
            ll_table: None,
            of_table: None,
            ml_table: None,
            rep: [1, 4, 8],
        }
    }
}

fn decode_literals(
    blk: &[u8],
    state: &mut FrameState,
    literals: &mut Vec<u8>,
) -> Result<usize, ZstdError> {
    if blk.is_empty() {
        return Err(ZstdError::CorruptData("empty compressed block"));
    }
    literals.clear();
    let b0 = blk[0];
    let lit_type = b0 & 3;
    let size_fmt = (b0 >> 2) & 3;
    match lit_type {
        0 | 1 => {
            let (regen_size, hdr_len) = match size_fmt {
                0 | 2 => (usize::from(b0 >> 3), 1usize),
                1 => {
                    if blk.len() < 2 {
                        return Err(ZstdError::CorruptData("truncated 2B literal header"));
                    }
                    ((usize::from(b0) >> 4) | (usize::from(blk[1]) << 4), 2usize)
                }
                _ => {
                    if blk.len() < 3 {
                        return Err(ZstdError::CorruptData("truncated 3B literal header"));
                    }
                    (
                        (usize::from(b0) >> 4)
                            | (usize::from(blk[1]) << 4)
                            | (usize::from(blk[2]) << 12),
                        3usize,
                    )
                }
            };
            if regen_size > MAX_BLOCK_SIZE {
                return Err(ZstdError::CorruptData("raw/RLE literals exceed 128 KiB"));
            }
            if lit_type == 0 {
                if hdr_len + regen_size > blk.len() {
                    return Err(ZstdError::CorruptData("raw literals overrun block"));
                }
                literals.extend_from_slice(&blk[hdr_len..hdr_len + regen_size]);
                Ok(hdr_len + regen_size)
            } else {
                if hdr_len >= blk.len() {
                    return Err(ZstdError::CorruptData("missing RLE literal byte"));
                }
                literals.resize(regen_size, blk[hdr_len]);
                Ok(hdr_len + 1)
            }
        }
        2 | 3 => {
            let (four_streams, hdr_len, regen_size, comp_size) = match size_fmt {
                0 | 1 => {
                    if blk.len() < 3 {
                        return Err(ZstdError::CorruptData("truncated 3B Huffman header"));
                    }
                    let h = (u32::from_le_bytes([blk[0], blk[1], blk[2], 0])) >> 4;
                    (
                        size_fmt == 1,
                        3usize,
                        (h & 0x3FF) as usize,
                        ((h >> 10) & 0x3FF) as usize,
                    )
                }
                2 => {
                    if blk.len() < 4 {
                        return Err(ZstdError::CorruptData("truncated 4B Huffman header"));
                    }
                    let h = u32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]) >> 4;
                    (
                        true,
                        4usize,
                        (h & 0x3FFF) as usize,
                        ((h >> 14) & 0x3FFF) as usize,
                    )
                }
                _ => {
                    if blk.len() < 5 {
                        return Err(ZstdError::CorruptData("truncated 5B Huffman header"));
                    }
                    let h =
                        u64::from_le_bytes([blk[0], blk[1], blk[2], blk[3], blk[4], 0, 0, 0]) >> 4;
                    (
                        true,
                        5usize,
                        (h & 0x3_FFFF) as usize,
                        ((h >> 18) & 0x3_FFFF) as usize,
                    )
                }
            };
            if regen_size > MAX_BLOCK_SIZE || hdr_len + comp_size > blk.len() {
                return Err(ZstdError::CorruptData("Huffman literal size invalid"));
            }
            let payload = &blk[hdr_len..hdr_len + comp_size];
            let stream_start = if lit_type == 2 {
                let (ht, tree_bytes) = HuffmanTable::decode_from_description(payload)?;
                state.huffman = Some(ht);
                tree_bytes
            } else {
                if state.huffman.is_none() {
                    return Err(ZstdError::CorruptData("treeless literals without tree"));
                }
                0
            };
            let ht = state
                .huffman
                .as_ref()
                .ok_or(ZstdError::CorruptData("missing Huffman tree"))?;
            let streams = payload
                .get(stream_start..)
                .ok_or(ZstdError::CorruptData("missing Huffman stream data"))?;
            if !four_streams {
                ht.decode_stream(streams, regen_size, literals)?;
            } else {
                if streams.len() < 6 {
                    return Err(ZstdError::CorruptData("missing 4-stream jump table"));
                }
                let s1_len = usize::from(u16::from_le_bytes([streams[0], streams[1]]));
                let s2_len = usize::from(u16::from_le_bytes([streams[2], streams[3]]));
                let s3_len = usize::from(u16::from_le_bytes([streams[4], streams[5]]));
                let rest = &streams[6..];
                if s1_len + s2_len + s3_len > rest.len() {
                    return Err(ZstdError::CorruptData("4-stream jump table out of range"));
                }
                let each = regen_size.div_ceil(4);
                let last_len = regen_size.saturating_sub(each * 3);
                if each * 3 > regen_size {
                    return Err(ZstdError::CorruptData("4-stream split exceeds regen_size"));
                }
                let p1 = &rest[..s1_len];
                let p2 = &rest[s1_len..s1_len + s2_len];
                let p3 = &rest[s1_len + s2_len..s1_len + s2_len + s3_len];
                let p4 = &rest[s1_len + s2_len + s3_len..];
                ht.decode_stream(p1, each, literals)?;
                ht.decode_stream(p2, each, literals)?;
                ht.decode_stream(p3, each, literals)?;
                ht.decode_stream(p4, last_len, literals)?;
            }
            Ok(hdr_len + comp_size)
        }
        _ => unreachable!(),
    }
}

fn select_seq_table(
    src: &mut &[u8],
    mode: u8,
    prev: &Option<FseTable>,
    default_norm: &[i16],
    default_log: u8,
    max_sym: usize,
    max_log: u8,
) -> Result<FseTable, ZstdError> {
    match mode {
        0 => FseTable::from_norm(default_norm, default_log),
        1 => {
            let sym = *src
                .first()
                .ok_or(ZstdError::CorruptData("missing RLE sequence symbol"))?;
            *src = &src[1..];
            if usize::from(sym) > max_sym {
                return Err(ZstdError::CorruptData("RLE sequence symbol out of range"));
            }
            Ok(FseTable::from_rle(sym))
        }
        2 => {
            let (tbl, used) = FseTable::read_ncount(src, max_sym, max_log)?;
            *src = &src[used..];
            Ok(tbl)
        }
        3 => prev.clone().ok_or(ZstdError::CorruptData(
            "repeat sequence table without prior",
        )),
        _ => unreachable!(),
    }
}

fn decode_sequences_and_execute(
    mut seq_sec: &[u8],
    literals: &[u8],
    state: &mut FrameState,
    window_limit: usize,
    frame_start: usize,
    out: &mut Vec<u8>,
) -> Result<(), ZstdError> {
    if seq_sec.is_empty() {
        return Err(ZstdError::CorruptData("empty sequences section"));
    }
    let b0 = seq_sec[0];
    let (num_seq, hdr_len) = if b0 == 0 {
        (0usize, 1usize)
    } else if b0 < 128 {
        (usize::from(b0), 1usize)
    } else if b0 < 255 {
        if seq_sec.len() < 2 {
            return Err(ZstdError::CorruptData("truncated sequence count"));
        }
        (
            ((usize::from(b0) - 128) << 8) + usize::from(seq_sec[1]),
            2usize,
        )
    } else {
        if seq_sec.len() < 3 {
            return Err(ZstdError::CorruptData("truncated 3B sequence count"));
        }
        (
            usize::from(u16::from_le_bytes([seq_sec[1], seq_sec[2]])) + 0x7F00,
            3usize,
        )
    };
    seq_sec = &seq_sec[hdr_len..];

    if num_seq == 0 {
        if out.len() - frame_start + literals.len() > DEFAULT_MAX_OUTPUT {
            return Err(ZstdError::OutputLimitExceeded);
        }
        out.extend_from_slice(literals);
        return Ok(());
    }
    if seq_sec.is_empty() {
        return Err(ZstdError::CorruptData("missing sequence compression modes"));
    }
    let modes = seq_sec[0];
    if (modes & 0x03) != 0 {
        return Err(ZstdError::CorruptData(
            "non-zero reserved sequence mode bits",
        ));
    }
    seq_sec = &seq_sec[1..];
    let ll_mode = (modes >> 6) & 3;
    let of_mode = (modes >> 4) & 3;
    let ml_mode = (modes >> 2) & 3;

    let ll_tbl = select_seq_table(
        &mut seq_sec,
        ll_mode,
        &state.ll_table,
        &LL_DEFAULT_NORM,
        6,
        35,
        9,
    )?;
    let of_tbl = select_seq_table(
        &mut seq_sec,
        of_mode,
        &state.of_table,
        &OF_DEFAULT_NORM,
        5,
        31,
        8,
    )?;
    let ml_tbl = select_seq_table(
        &mut seq_sec,
        ml_mode,
        &state.ml_table,
        &ML_DEFAULT_NORM,
        6,
        52,
        9,
    )?;
    state.ll_table = Some(ll_tbl.clone());
    state.of_table = Some(of_tbl.clone());
    state.ml_table = Some(ml_tbl.clone());

    let mut br = BwdBitReader::init(seq_sec)?;
    let ll_mask = (1usize << ll_tbl.table_log) - 1;
    let of_mask = (1usize << of_tbl.table_log) - 1;
    let ml_mask = (1usize << ml_tbl.table_log) - 1;

    let mut ll_state = br.read_bits(ll_tbl.table_log) as usize & ll_mask;
    let mut of_state = br.read_bits(of_tbl.table_log) as usize & of_mask;
    let mut ml_state = br.read_bits(ml_tbl.table_log) as usize & ml_mask;
    if !br.reload() && br.overflowed() {
        return Err(ZstdError::CorruptData("truncated FSE sequence init"));
    }

    let mut lit_pos = 0usize;
    for seq_idx in 0..num_seq {
        let ll_e = ll_tbl.entries[ll_state];
        let of_e = of_tbl.entries[of_state];
        let ml_e = ml_tbl.entries[ml_state];

        let of_code = of_e.symbol;
        let (ll_base, ll_bits) = *LL_BASE_EXTRA
            .get(usize::from(ll_e.symbol))
            .ok_or(ZstdError::CorruptData("invalid LL code"))?;
        let (ml_base, ml_bits) = *ML_BASE_EXTRA
            .get(usize::from(ml_e.symbol))
            .ok_or(ZstdError::CorruptData("invalid ML code"))?;

        // Read order in RFC 8878 §3.1.1.3.2: Offset -> MatchLength -> LiteralLength
        let of_extra = br.read_bits_checked(of_code)?;
        let offset_val = (1u32 << of_code) + of_extra;
        let ml = ml_base as usize + br.read_bits_checked(ml_bits)? as usize;
        let ll = ll_base as usize + br.read_bits_checked(ll_bits)? as usize;

        let actual_off = if offset_val > 3 {
            let off = offset_val - 3;
            state.rep[2] = state.rep[1];
            state.rep[1] = state.rep[0];
            state.rep[0] = off;
            off as usize
        } else if ll > 0 {
            match offset_val {
                1 => state.rep[0] as usize,
                2 => {
                    let v = state.rep[1];
                    state.rep.swap(1, 0);
                    v as usize
                }
                3 => {
                    let v = state.rep[2];
                    state.rep[2] = state.rep[1];
                    state.rep[1] = state.rep[0];
                    state.rep[0] = v;
                    v as usize
                }
                _ => unreachable!(),
            }
        } else {
            match offset_val {
                1 => {
                    let v = state.rep[1];
                    state.rep.swap(1, 0);
                    v as usize
                }
                2 => {
                    let v = state.rep[2];
                    state.rep[2] = state.rep[1];
                    state.rep[1] = state.rep[0];
                    state.rep[0] = v;
                    v as usize
                }
                3 => {
                    let v = state.rep[0]
                        .checked_sub(1)
                        .ok_or(ZstdError::CorruptData("zero repeated offset"))?;
                    if v == 0 {
                        return Err(ZstdError::CorruptData("zero adjusted repeated offset"));
                    }
                    state.rep[2] = state.rep[1];
                    state.rep[1] = state.rep[0];
                    state.rep[0] = v;
                    v as usize
                }
                _ => unreachable!(),
            }
        };

        if lit_pos + ll > literals.len() {
            return Err(ZstdError::CorruptData("sequence literal length overrun"));
        }
        if out.len() - frame_start + ll + ml > DEFAULT_MAX_OUTPUT {
            return Err(ZstdError::OutputLimitExceeded);
        }
        out.extend_from_slice(&literals[lit_pos..lit_pos + ll]);
        lit_pos += ll;

        let produced = out.len() - frame_start;
        if actual_off == 0 || actual_off > produced || actual_off > window_limit {
            return Err(ZstdError::CorruptData("sequence match offset out of range"));
        }
        let match_start = out.len() - actual_off;
        for m in 0..ml {
            let b = out[match_start + m];
            out.push(b);
        }

        if seq_idx + 1 < num_seq {
            let ll_next = br.read_bits_checked(ll_e.nb_bits)? as usize;
            let ml_next = br.read_bits_checked(ml_e.nb_bits)? as usize;
            let of_next = br.read_bits_checked(of_e.nb_bits)? as usize;
            ll_state = (usize::from(ll_e.new_state) + ll_next) & ll_mask;
            ml_state = (usize::from(ml_e.new_state) + ml_next) & ml_mask;
            of_state = (usize::from(of_e.new_state) + of_next) & of_mask;
        }
    }

    if !br.finished() {
        return Err(ZstdError::CorruptData(
            "sequence bitstream trailing bits mismatch",
        ));
    }
    if out.len() - frame_start + (literals.len() - lit_pos) > DEFAULT_MAX_OUTPUT {
        return Err(ZstdError::OutputLimitExceeded);
    }
    out.extend_from_slice(&literals[lit_pos..]);
    Ok(())
}

/// Decompresses one or more RFC 8878 Zstandard frames (up to `max_output` bytes).
pub fn decompress_zstd(src: &[u8], max_output: usize) -> Result<Vec<u8>, ZstdError> {
    let cap = max_output.min(DEFAULT_MAX_OUTPUT);
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut literals = Vec::new();

    while pos < src.len() {
        if pos + 4 > src.len() {
            return Err(ZstdError::UnexpectedEof);
        }
        let magic = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
        pos += 4;
        if (magic & ZSTD_SKIPPABLE_MAGIC_MASK) == ZSTD_SKIPPABLE_MAGIC_BASE {
            if pos + 4 > src.len() {
                return Err(ZstdError::UnexpectedEof);
            }
            let skip_sz =
                u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]) as usize;
            pos += 4;
            if pos + skip_sz > src.len() {
                return Err(ZstdError::UnexpectedEof);
            }
            pos += skip_sz;
            continue;
        }
        if magic != ZSTD_MAGIC {
            return Err(ZstdError::CorruptData("invalid ZSTD frame magic"));
        }

        if pos >= src.len() {
            return Err(ZstdError::UnexpectedEof);
        }
        let fhd = src[pos];
        pos += 1;
        if ((fhd >> 3) & 1) != 0 {
            return Err(ZstdError::CorruptData("non-zero reserved bit in FHD"));
        }
        let dict_id_flag = fhd & 3;
        let checksum_flag = ((fhd >> 2) & 1) != 0;
        let single_segment = ((fhd >> 5) & 1) != 0;
        let fcs_flag = (fhd >> 6) & 3;

        let mut window_size = 8 * 1024 * 1024usize;
        if !single_segment {
            if pos >= src.len() {
                return Err(ZstdError::UnexpectedEof);
            }
            let wd = src[pos];
            pos += 1;
            let exp = wd >> 3;
            let mant = u64::from(wd & 7);
            let wbase = 1u64 << (10 + exp);
            let w = wbase + mant * (wbase >> 3);
            window_size = w.min(DEFAULT_MAX_OUTPUT as u64) as usize;
        }
        let dict_len = match dict_id_flag {
            0 => 0usize,
            1 => 1,
            2 => 2,
            _ => 4,
        };
        if pos + dict_len > src.len() {
            return Err(ZstdError::UnexpectedEof);
        }
        if dict_len > 0 {
            let mut nonzero = false;
            for &b in &src[pos..pos + dict_len] {
                if b != 0 {
                    nonzero = true;
                }
            }
            if nonzero {
                return Err(ZstdError::Unsupported("external ZSTD dictionaries"));
            }
        }
        pos += dict_len;

        let fcs_bytes = match (fcs_flag, single_segment) {
            (0, false) => 0usize,
            (0, true) => 1,
            (1, _) => 2,
            (2, _) => 4,
            (3, _) => 8,
            _ => unreachable!(),
        };
        if pos + fcs_bytes > src.len() {
            return Err(ZstdError::UnexpectedEof);
        }
        let fcs: Option<usize> = match fcs_bytes {
            0 => None,
            1 => Some(usize::from(src[pos])),
            2 => Some(usize::from(u16::from_le_bytes([src[pos], src[pos + 1]])) + 256),
            4 => Some(
                u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]) as usize,
            ),
            8 => {
                let v = u64::from_le_bytes([
                    src[pos],
                    src[pos + 1],
                    src[pos + 2],
                    src[pos + 3],
                    src[pos + 4],
                    src[pos + 5],
                    src[pos + 6],
                    src[pos + 7],
                ]);
                if v > cap as u64 {
                    return Err(ZstdError::OutputLimitExceeded);
                }
                Some(v as usize)
            }
            _ => None,
        };
        pos += fcs_bytes;
        if let Some(expected_sz) = fcs {
            if out.len() + expected_sz > cap {
                return Err(ZstdError::OutputLimitExceeded);
            }
            if single_segment {
                window_size = expected_sz.max(1);
            }
            out.reserve(expected_sz);
        }

        let frame_start = out.len();
        let mut fstate = FrameState::new();
        loop {
            if pos + 3 > src.len() {
                return Err(ZstdError::UnexpectedEof);
            }
            let bh = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], 0]);
            pos += 3;
            let last_block = (bh & 1) != 0;
            let block_type = (bh >> 1) & 3;
            let block_size = (bh >> 3) as usize;
            match block_type {
                0 => {
                    if block_size > MAX_BLOCK_SIZE || pos + block_size > src.len() {
                        return Err(ZstdError::CorruptData("raw block out of bounds"));
                    }
                    if out.len() + block_size > cap {
                        return Err(ZstdError::OutputLimitExceeded);
                    }
                    out.extend_from_slice(&src[pos..pos + block_size]);
                    pos += block_size;
                }
                1 => {
                    if block_size > MAX_BLOCK_SIZE || pos >= src.len() {
                        return Err(ZstdError::CorruptData("RLE block out of bounds"));
                    }
                    if out.len() + block_size > cap {
                        return Err(ZstdError::OutputLimitExceeded);
                    }
                    let byte = src[pos];
                    pos += 1;
                    out.resize(out.len() + block_size, byte);
                }
                2 => {
                    if block_size > MAX_BLOCK_SIZE || pos + block_size > src.len() {
                        return Err(ZstdError::CorruptData("compressed block out of bounds"));
                    }
                    let blk = &src[pos..pos + block_size];
                    pos += block_size;
                    let lit_used = decode_literals(blk, &mut fstate, &mut literals)?;
                    decode_sequences_and_execute(
                        &blk[lit_used..],
                        &literals,
                        &mut fstate,
                        window_size,
                        frame_start,
                        &mut out,
                    )?;
                    if out.len() > cap {
                        return Err(ZstdError::OutputLimitExceeded);
                    }
                }
                _ => return Err(ZstdError::CorruptData("reserved ZSTD block type 3")),
            }
            if last_block {
                break;
            }
        }

        if let Some(expected_sz) = fcs
            && out.len() - frame_start != expected_sz
        {
            return Err(ZstdError::CorruptData(
                "decoded frame length disagrees with Frame_Content_Size",
            ));
        }

        if checksum_flag {
            if pos + 4 > src.len() {
                return Err(ZstdError::UnexpectedEof);
            }
            let expected = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
            pos += 4;
            let actual = (xxh64(&out[frame_start..], 0) & 0xFFFF_FFFF) as u32;
            if actual != expected {
                return Err(ZstdError::ChecksumMismatch { expected, actual });
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::{Command, Stdio};

    #[test]
    fn decodes_skippable_and_raw_and_rle_zstd_frames() {
        // Skippable frame + Raw block ("hello")
        let mut raw_stream = Vec::new();
        raw_stream.extend_from_slice(&0x184D_2A53u32.to_le_bytes());
        raw_stream.extend_from_slice(&4u32.to_le_bytes());
        raw_stream.extend_from_slice(b"SKIP");
        raw_stream.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());
        // FHD: single_segment=1 (0x20), fcs_flag=0 (1B), checksum=1 (0x04) => 0x24
        raw_stream.push(0x24);
        raw_stream.push(5); // FCS = 5
        // Block hdr: last=1, type=0 (raw), size=5 => (5 << 3) | 1 = 41
        raw_stream.extend_from_slice(&41u32.to_le_bytes()[..3]);
        raw_stream.extend_from_slice(b"hello");
        let cksum = (xxh64(b"hello", 0) & 0xFFFF_FFFF) as u32;
        raw_stream.extend_from_slice(&cksum.to_le_bytes());
        assert_eq!(
            decompress_zstd(&raw_stream, 1024).expect("raw zstd decode"),
            b"hello"
        );

        // Bad checksum fails honestly
        let mut bad = raw_stream.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert!(matches!(
            decompress_zstd(&bad, 1024),
            Err(ZstdError::ChecksumMismatch { .. })
        ));

        // RLE frame (1000x 'Z')
        let mut rle_stream = Vec::new();
        rle_stream.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());
        rle_stream.push(0x60); // single_segment=1, fcs_flag=1 (2B => +256)
        rle_stream.extend_from_slice(&(1000u16 - 256).to_le_bytes());
        // Block hdr: last=1, type=1 (RLE), size=1000 => (1000 << 3) | (1 << 1) | 1 = 8003
        rle_stream.extend_from_slice(&8003u32.to_le_bytes()[..3]);
        rle_stream.push(b'Z');
        assert_eq!(
            decompress_zstd(&rle_stream, 4096).expect("rle zstd decode"),
            vec![b'Z'; 1000]
        );
    }

    #[test]
    fn roundtrips_compressed_ptx_with_system_zstd_levels_and_fatbin() {
        let zstd_ok = Command::new("zstd").arg("--version").output().is_ok();
        if !zstd_ok {
            return;
        }
        let small =
            b".version 7.8\n.target sm_61\n.address_size 64\n.visible .entry k0() { ret; }\n";
        // Large realistic PTX-like repetitive text (> 4 KiB to trigger 4-stream Huffman, FSE NCount, repeat tables & multiple offsets)
        let mut large = String::new();
        large.push_str(".version 7.8\n.target sm_61\n.address_size 64\n.visible .const .align 4 .u32 c_lut[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};\n");
        for i in 0..80 {
            large.push_str(&format!(
                ".visible .entry kern_{i}(.param .u64 p{i}) {{ .reg .u64 %rd<4>; ld.param.u64 %rd1, [p{i}]; st.global.u32 [%rd1+{}], {}; ret; }}\n",
                i * 4,
                i * 7 + 3
            ));
        }

        for level in ["-1", "-3", "-9", "-15", "--no-check", "--check"] {
            for payload in [&small[..], large.as_bytes()] {
                let mut cmd = Command::new("zstd");
                cmd.arg("-q").arg("-c");
                if level != "--no-check" && level != "--check" {
                    cmd.arg("-c").arg("--check").arg(level);
                } else {
                    cmd.arg(level);
                }
                let mut child = cmd
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()
                    .expect("spawn zstd");
                child
                    .stdin
                    .as_mut()
                    .expect("stdin")
                    .write_all(payload)
                    .expect("write zstd");
                let out = child.wait_with_output().expect("wait zstd");
                assert!(out.status.success(), "zstd failed for {level}");
                let decoded = decompress_zstd(&out.stdout, payload.len() * 2 + 1024)
                    .unwrap_or_else(|e| {
                        panic!(
                            "zstd_dec failed (level={level}, len={}): {e}",
                            payload.len()
                        )
                    });
                assert_eq!(decoded.as_slice(), payload, "mismatch for level={level}");

                // Wrap inside an NVIDIA 0xBA55ED50 fatbin container with FATBIN_FLAG_ZSTD and extract!
                let comp = &out.stdout;
                let padded = (comp.len() + 7) & !7;
                let mut ehdr = [0u8; 64];
                ehdr[0..2].copy_from_slice(&crate::fatbin::FATBIN_KIND_PTX.to_le_bytes());
                ehdr[4..8].copy_from_slice(&64u32.to_le_bytes());
                ehdr[8..16].copy_from_slice(&(padded as u64).to_le_bytes());
                ehdr[16..20].copy_from_slice(&(comp.len() as u32).to_le_bytes());
                ehdr[28..32].copy_from_slice(&61u32.to_le_bytes());
                ehdr[40..48].copy_from_slice(&crate::fatbin::FATBIN_FLAG_ZSTD.to_le_bytes());
                ehdr[56..64].copy_from_slice(&(payload.len() as u64).to_le_bytes());
                let mut fb = Vec::new();
                fb.extend_from_slice(&crate::fatbin::FATBIN_MAGIC.to_le_bytes());
                fb.extend_from_slice(&1u16.to_le_bytes());
                fb.extend_from_slice(&16u16.to_le_bytes());
                fb.extend_from_slice(&((64 + padded) as u64).to_le_bytes());
                fb.extend_from_slice(&ehdr);
                fb.extend_from_slice(comp);
                fb.resize(fb.len() + (padded - comp.len()), 0);
                let extracted =
                    crate::fatbin::extract_ptx_from_fatbin(&fb).expect("extract ZSTD fatbin");
                assert_eq!(extracted.as_bytes(), payload);
            }
        }
    }
}
