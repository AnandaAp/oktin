//! Native `.oktin` multi-tier quantization ladder (`Q2_I64` -> `Q8_G64`, group size `G = 64`),
//! per-layer mixed-precision topology rules, and honest KL-divergence quality evaluation.

use std::fmt;

pub const LADDER_GROUP_SIZE: usize = 64;

/// Quantization tier supported by the `.oktin` block ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantTier {
    /// Experimental 2-bit non-linear/symmetric (18 B / 64 elems, ~2.25 bpw).
    Q2I64,
    /// 3-bit packed (26 B / 64 elems, ~3.25 bpw).
    Q3I64,
    /// 4-bit compact non-linear codebook (34 B / 64 elems, ~4.25 bpw).
    Q4I64,
    /// 4-bit default symmetric (34 B / 64 elems, ~4.25 bpw; fast GPU/CPU path).
    Q4G64,
    /// 5-bit symmetric (42 B / 64 elems, ~5.25 bpw).
    Q5G64,
    /// 6-bit symmetric (50 B / 64 elems, ~6.25 bpw).
    Q6G64,
    /// 8-bit symmetric gold reference (66 B / 64 elems, ~8.25 bpw).
    Q8G64,
}

impl QuantTier {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "q2_i64" | "q2" => Some(Self::Q2I64),
            "q3_i64" | "q3" => Some(Self::Q3I64),
            "q4_i64" => Some(Self::Q4I64),
            "q4_g64" | "q4" => Some(Self::Q4G64),
            "q5_g64" | "q5" => Some(Self::Q5G64),
            "q6_g64" | "q6" => Some(Self::Q6G64),
            "q8_g64" | "q8" | "q8_0" => Some(Self::Q8G64),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q2I64 => "Q2_I64",
            Self::Q3I64 => "Q3_I64",
            Self::Q4I64 => "Q4_I64",
            Self::Q4G64 => "Q4_G64",
            Self::Q5G64 => "Q5_G64",
            Self::Q6G64 => "Q6_G64",
            Self::Q8G64 => "Q8_G64",
        }
    }

    /// Exact byte size of one 64-element block (little-endian, `f16` scale + packed codes).
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q2I64 => 18, // 2B scale + 16B (64 x 2-bit)
            Self::Q3I64 => 26, // 2B scale + 24B (64 x 3-bit)
            Self::Q4I64 => 34, // 2B scale + 32B (64 x 4-bit codebook index)
            Self::Q4G64 => 34, // 2B scale + 32B (64 x 4-bit symmetric)
            Self::Q5G64 => 42, // 2B scale + 32B low 4-bit + 8B high-bit plane
            Self::Q6G64 => 50, // 2B scale + 48B (64 x 6-bit)
            Self::Q8G64 => 66, // 2B scale + 64B (64 x i8)
        }
    }

    /// Effective bits per weight including the per-group `f16` scale.
    pub fn bits_per_weight(self) -> f32 {
        (self.block_bytes() * 8) as f32 / LADDER_GROUP_SIZE as f32
    }

    /// Upgrades one tier up the ladder (saturating at `Q8_G64`).
    pub fn upgrade(self) -> Self {
        match self {
            Self::Q2I64 => Self::Q3I64,
            Self::Q3I64 => Self::Q4I64,
            Self::Q4I64 | Self::Q4G64 => Self::Q5G64,
            Self::Q5G64 => Self::Q6G64,
            Self::Q6G64 | Self::Q8G64 => Self::Q8G64,
        }
    }

    /// Per-layer mixed-precision topology policy for `--quant auto` / `oktin tune`.
    pub fn for_tensor(name: &str, bulk: Self, total_layers: usize) -> Self {
        if name.contains("embed_tokens")
            || name.contains("token_embd")
            || name.contains("lm_head")
            || name.contains("output.weight")
        {
            return bulk.max(Self::Q6G64);
        }
        // Protect first 2 & last 2 transformer blocks (highest KL sensitivity).
        if let Some(idx) = extract_layer_index(name)
            && (idx < 2 || (total_layers >= 4 && idx + 2 >= total_layers))
        {
            return bulk.upgrade();
        }
        // Protect attention v_proj / o_proj when running Q4 or below.
        if bulk <= Self::Q4G64 && (name.contains("v_proj") || name.contains("o_proj")) {
            return bulk.upgrade();
        }
        bulk
    }
}

impl fmt::Display for QuantTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn extract_layer_index(name: &str) -> Option<usize> {
    let rest = name
        .strip_prefix("model.layers.")
        .or_else(|| name.strip_prefix("layers."))?;
    rest.split('.').next()?.parse::<usize>().ok()
}

/// IEEE-754 binary16 encode (round-to-nearest-even with subnormal preservation).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }

    let mut e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }

    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let sticky = m & ((1u32 << (shift - 1)) - 1);
        let mut sub = m >> shift;
        if (m & half) != 0 && (sticky != 0 || (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let mut h_mant = (mant >> 13) as u16;
    let round_bit = mant & 0x1000;
    let sticky = mant & 0x0FFF;
    if round_bit != 0 && (sticky != 0 || (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            e += 1;
            if e >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((e as u16) << 10) | h_mant
}

#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let exp32 = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | exp32 | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let exp32 = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | exp32 | (mant << 13))
}

/// Exact NormalFloat4 (NF4, QLoRA NeurIPS 2023) codebook for `Q4_I64` (normalized to `[-1.0, 1.0]`).
const Q4_I64_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.091050036,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

fn nearest_codebook_idx(x: f32) -> u8 {
    let mut best = 0usize;
    let mut best_err = f32::MAX;
    for (i, &c) in Q4_I64_CODEBOOK.iter().enumerate() {
        let e = (x - c).abs();
        if e < best_err {
            best_err = e;
            best = i;
        }
    }
    best as u8
}

/// Quantizes a single 64-element block into the requested `.oktin` tier.
/// Non-finite inputs (`NaN`/`Inf`) are sanitized to `0.0` before scaling.
pub fn quantize_block(tier: QuantTier, src: &[f32; LADDER_GROUP_SIZE]) -> Vec<u8> {
    let mut clean = [0.0f32; LADDER_GROUP_SIZE];
    let mut max_abs = 0.0f32;
    for (dst, &v) in clean.iter_mut().zip(src.iter()) {
        if v.is_finite() {
            *dst = v;
            max_abs = max_abs.max(v.abs());
        }
    }
    let src = &clean;
    if max_abs == 0.0 {
        // Exact zero block across all tiers (prevents mid-riser Q2/Q3 from decoding to non-zero).
        return vec![0u8; tier.block_bytes()];
    }
    let scale = max_abs.min(65504.0);
    let scale_f16 = f32_to_f16_bits(scale);
    let eff_scale = f16_bits_to_f32(scale_f16);
    let eff_scale = if eff_scale.is_finite() {
        eff_scale.max(1e-12)
    } else {
        1.0
    };

    let mut out = Vec::with_capacity(tier.block_bytes());
    out.extend_from_slice(&scale_f16.to_le_bytes());

    match tier {
        QuantTier::Q8G64 => {
            let s = eff_scale / 127.0;
            for &v in src {
                out.push((v / s).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        QuantTier::Q6G64 => {
            let s = eff_scale / 31.0;
            let mut vals = [0u8; LADDER_GROUP_SIZE];
            for (i, &v) in src.iter().enumerate() {
                vals[i] = ((v / s).round().clamp(-31.0, 31.0) as i8 + 32) as u8;
            }
            for chunk in vals.as_chunks::<4>().0 {
                let b0 = (chunk[0] & 0x3F) | ((chunk[1] & 0x03) << 6);
                let b1 = ((chunk[1] >> 2) & 0x0F) | ((chunk[2] & 0x0F) << 4);
                let b2 = ((chunk[2] >> 4) & 0x03) | ((chunk[3] & 0x3F) << 2);
                out.extend_from_slice(&[b0, b1, b2]);
            }
        }
        QuantTier::Q5G64 => {
            let s = eff_scale / 15.0;
            let mut low = [0u8; 32];
            let mut high = [0u8; 8];
            for (i, &v) in src.iter().enumerate() {
                let q = ((v / s).round().clamp(-15.0, 15.0) as i8 + 16) as u8;
                let byte_idx = i / 2;
                if i % 2 == 0 {
                    low[byte_idx] |= q & 0x0F;
                } else {
                    low[byte_idx] |= (q & 0x0F) << 4;
                }
                if (q & 0x10) != 0 {
                    high[i / 8] |= 1 << (i % 8);
                }
            }
            out.extend_from_slice(&low);
            out.extend_from_slice(&high);
        }
        QuantTier::Q4G64 => {
            let s = eff_scale / 7.0;
            for pair in src.as_chunks::<2>().0 {
                let q0 = ((pair[0] / s).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
                let q1 = ((pair[1] / s).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
                out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
        QuantTier::Q4I64 => {
            for pair in src.as_chunks::<2>().0 {
                let q0 = nearest_codebook_idx(pair[0] / eff_scale);
                let q1 = nearest_codebook_idx(pair[1] / eff_scale);
                out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
        QuantTier::Q3I64 => {
            // Symmetric 8-level mid-riser grid: {-3.5, -2.5, ..., +3.5} * (eff_scale / 3.5).
            let step = eff_scale / 3.5;
            let mut vals = [0u8; LADDER_GROUP_SIZE];
            for (i, &v) in src.iter().enumerate() {
                vals[i] = (v / step + 3.5).round().clamp(0.0, 7.0) as u8;
            }
            // Pack 8 x 3-bit values into 3 bytes (24 bits).
            for chunk in vals.as_chunks::<8>().0 {
                let mut acc = 0u32;
                for (j, &q) in chunk.iter().enumerate() {
                    acc |= ((q & 0x07) as u32) << (j * 3);
                }
                let bytes = acc.to_le_bytes();
                out.extend_from_slice(&bytes[..3]);
            }
        }
        QuantTier::Q2I64 => {
            // Symmetric 4-level mid-riser grid: {-1.5, -0.5, +0.5, +1.5} * (eff_scale / 1.5).
            let step = eff_scale / 1.5;
            for chunk in src.as_chunks::<4>().0 {
                let mut b = 0u8;
                for (j, &v) in chunk.iter().enumerate() {
                    let q = (v / step + 1.5).round().clamp(0.0, 3.0) as u8;
                    b |= (q & 0x03) << (j * 2);
                }
                out.push(b);
            }
        }
    }
    out
}

/// Dequantizes a single 64-element `.oktin` ladder block back to `f32`.
pub fn dequantize_block(tier: QuantTier, block: &[u8]) -> Option<[f32; LADDER_GROUP_SIZE]> {
    if block.len() < tier.block_bytes() {
        return None;
    }
    let eff_scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let eff_scale = if eff_scale.is_finite() {
        eff_scale
    } else {
        0.0
    };
    let data = &block[2..];
    let mut out = [0.0f32; LADDER_GROUP_SIZE];

    match tier {
        QuantTier::Q8G64 => {
            let s = eff_scale / 127.0;
            for (i, &b) in data.iter().take(LADDER_GROUP_SIZE).enumerate() {
                out[i] = (b as i8 as f32) * s;
            }
        }
        QuantTier::Q6G64 => {
            let s = eff_scale / 31.0;
            let q = unpack_q6_g64(data.first_chunk::<48>()?);
            for (dst, &v) in out.iter_mut().zip(&q) {
                *dst = (v as f32) * s;
            }
        }
        QuantTier::Q5G64 => {
            let s = eff_scale / 15.0;
            let q = unpack_q5_g64(data.first_chunk::<40>()?);
            for (dst, &v) in out.iter_mut().zip(&q) {
                *dst = (v as f32) * s;
            }
        }
        QuantTier::Q4G64 => {
            let s = eff_scale / 7.0;
            for (i, &b) in data.iter().take(32).enumerate() {
                out[i * 2] = ((b & 0x0F) as i8 - 8) as f32 * s;
                out[i * 2 + 1] = (((b >> 4) & 0x0F) as i8 - 8) as f32 * s;
            }
        }
        QuantTier::Q4I64 => {
            for (i, &b) in data.iter().take(32).enumerate() {
                out[i * 2] = Q4_I64_CODEBOOK[(b & 0x0F) as usize] * eff_scale;
                out[i * 2 + 1] = Q4_I64_CODEBOOK[((b >> 4) & 0x0F) as usize] * eff_scale;
            }
        }
        QuantTier::Q3I64 => {
            let step = eff_scale / 3.5;
            for (gi, chunk) in data.as_chunks::<3>().0.iter().take(8).enumerate() {
                let acc = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], 0]);
                for j in 0..8 {
                    let q = ((acc >> (j * 3)) & 0x07) as f32 - 3.5;
                    out[gi * 8 + j] = q * step;
                }
            }
        }
        QuantTier::Q2I64 => {
            let step = eff_scale / 1.5;
            for (i, &b) in data.iter().take(16).enumerate() {
                for j in 0..4 {
                    let q = ((b >> (j * 2)) & 0x03) as f32 - 1.5;
                    out[i * 4 + j] = q * step;
                }
            }
        }
    }
    Some(out)
}

/// Host-resident quantized weight matrix for any `.oktin` ladder tier (`Q2_I64`–`Q8_G64`).
///
/// Each row stores `in_dim / 64` contiguous fixed-size blocks (`tier.block_bytes()` bytes each).
#[derive(Debug, Clone)]
pub struct LadderMatrix {
    pub tier: QuantTier,
    pub out_dim: usize,
    pub in_dim: usize,
    pub blocks: Vec<u8>,
}

impl LadderMatrix {
    /// Quantizes raw little-endian BF16 weights (`[out_dim, in_dim]`) into `tier`.
    /// Returns `None` if `in_dim` is not a multiple of `LADDER_GROUP_SIZE` or `raw` is too short.
    pub fn from_bf16_bytes(
        tier: QuantTier,
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Option<Self> {
        if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(LADDER_GROUP_SIZE) {
            return None;
        }
        let expected_bytes = out_dim.checked_mul(in_dim)?.checked_mul(2)?;
        if raw.len() < expected_bytes {
            return None;
        }
        let gpr = in_dim / LADDER_GROUP_SIZE;
        let bpb = tier.block_bytes();
        let total_blocks = out_dim.checked_mul(gpr)?;
        let mut blocks = Vec::with_capacity(total_blocks.checked_mul(bpb)?);
        let mut grp = [0.0f32; LADDER_GROUP_SIZE];

        for row in 0..out_dim {
            let row_byte_base = row * in_dim * 2;
            for g in 0..gpr {
                let g_base = row_byte_base + g * LADDER_GROUP_SIZE * 2;
                for (i, slot) in grp.iter_mut().enumerate() {
                    let b0 = raw[g_base + i * 2];
                    let b1 = raw[g_base + i * 2 + 1];
                    *slot = f32::from_bits((u16::from_le_bytes([b0, b1]) as u32) << 16);
                }
                blocks.extend_from_slice(&quantize_block(tier, &grp));
            }
        }
        Some(Self {
            tier,
            out_dim,
            in_dim,
            blocks,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.blocks.len()
    }

    /// Dequantizes row `row` into `dst` (must have length `self.in_dim`).
    pub fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.in_dim);
        let gpr = self.in_dim / LADDER_GROUP_SIZE;
        let bpb = self.tier.block_bytes();
        let row_base = row * gpr * bpb;
        for g in 0..gpr {
            let blk = &self.blocks[row_base + g * bpb..row_base + (g + 1) * bpb];
            if let Some(vals) = dequantize_block(self.tier, blk) {
                dst[g * LADDER_GROUP_SIZE..(g + 1) * LADDER_GROUP_SIZE].copy_from_slice(&vals);
            } else {
                dst[g * LADDER_GROUP_SIZE..(g + 1) * LADDER_GROUP_SIZE].fill(0.0);
            }
        }
    }

    /// Computes dot product between quantized row `row` and finite `f32` activation slice `x`.
    ///
    /// Preconditions: `row < self.out_dim` and `x.len() >= self.in_dim` (`in_dim` multiple of 64).
    /// Non-finite group scales (`NaN`/`±Inf`) are skipped (contributing `0.0`).
    pub fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        debug_assert!(
            row < self.out_dim
                && x.len() >= self.in_dim
                && self.in_dim.is_multiple_of(LADDER_GROUP_SIZE)
        );
        let gpr = self.in_dim / LADDER_GROUP_SIZE;
        let bpb = self.tier.block_bytes();
        let row_base = row * gpr * bpb;
        let row_bytes = &self.blocks[row_base..row_base + gpr * bpb];
        let x_row = &x[..self.in_dim];

        match self.tier {
            QuantTier::Q8G64 | QuantTier::Q6G64 | QuantTier::Q5G64 => {
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma() {
                    // SAFETY: AVX2+FMA verified above; `row_bytes` and `x_row` cover `gpr` full groups.
                    return unsafe { dot_ladder_row_avx2(self.tier, row_bytes, x_row) };
                }
                dot_ladder_row_scalar(self.tier, row_bytes, x_row)
            }
            _ => {
                let mut sum = 0.0f32;
                for (blk, xg) in row_bytes
                    .chunks_exact(bpb)
                    .zip(x_row.as_chunks::<LADDER_GROUP_SIZE>().0)
                {
                    let scale = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    if !scale.is_finite() {
                        continue;
                    }
                    if let Some(vals) = dequantize_block(self.tier, blk) {
                        let mut gsum = 0.0f32;
                        for (&w, &xv) in vals.iter().zip(xg) {
                            gsum += w * xv;
                        }
                        sum += gsum;
                    }
                }
                sum
            }
        }
    }

    /// Computes dot products for 4 consecutive rows simultaneously, reusing activation loads in
    /// registers for `Q8_G64`, `Q6_G64`, and `Q5_G64` on AVX2+FMA CPUs.
    pub fn dot_rows_4(&self, r0: usize, x: &[f32], out4: &mut [f32; 4]) {
        debug_assert!(
            r0 + 3 < self.out_dim
                && x.len() >= self.in_dim
                && self.in_dim.is_multiple_of(LADDER_GROUP_SIZE)
        );
        #[cfg(target_arch = "x86_64")]
        if matches!(
            self.tier,
            QuantTier::Q8G64 | QuantTier::Q6G64 | QuantTier::Q5G64
        ) && has_avx2_fma()
        {
            let gpr = self.in_dim / LADDER_GROUP_SIZE;
            let bpb = self.tier.block_bytes();
            let row_stride = gpr * bpb;
            let base = r0 * row_stride;
            if base + 4 * row_stride <= self.blocks.len() {
                // SAFETY: AVX2+FMA verified, bounds checked above, and `x.len() >= self.in_dim`.
                unsafe {
                    dot_ladder_4rows_avx2(
                        self.tier,
                        &self.blocks[base..base + 4 * row_stride],
                        row_stride,
                        gpr,
                        &x[..self.in_dim],
                        out4,
                    );
                }
                return;
            }
        }
        for (k, dst) in out4.iter_mut().enumerate() {
            *dst = self.dot_row(r0 + k, x);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[inline(always)]
fn unpack_q6_g64(data: &[u8; 48]) -> [i8; LADDER_GROUP_SIZE] {
    let mut out = [0i8; LADDER_GROUP_SIZE];
    for (gi, chunk) in data.as_chunks::<3>().0.iter().enumerate() {
        let (b0, b1, b2) = (chunk[0], chunk[1], chunk[2]);
        out[gi * 4] = (b0 & 0x3F) as i8 - 32;
        out[gi * 4 + 1] = (((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)) as i8 - 32;
        out[gi * 4 + 2] = (((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)) as i8 - 32;
        out[gi * 4 + 3] = ((b2 >> 2) & 0x3F) as i8 - 32;
    }
    out
}

#[inline(always)]
fn unpack_q5_g64(data: &[u8; 40]) -> [i8; LADDER_GROUP_SIZE] {
    let mut out = [0i8; LADDER_GROUP_SIZE];
    let &[.., h0, h1, h2, h3, h4, h5, h6, h7] = data;
    let hi_bits = u64::from_le_bytes([h0, h1, h2, h3, h4, h5, h6, h7]);
    for (i, &b) in data[..32].iter().enumerate() {
        let idx0 = i * 2;
        let idx1 = idx0 + 1;
        let h0 = (((hi_bits >> idx0) & 1) as u8) << 4;
        let h1 = (((hi_bits >> idx1) & 1) as u8) << 4;
        out[idx0] = ((b & 0x0F) | h0) as i8 - 16;
        out[idx1] = (((b >> 4) & 0x0F) | h1) as i8 - 16;
    }
    out
}

#[inline(always)]
fn dot_i8_x64_scalar(q: &[i8; LADDER_GROUP_SIZE], x: &[f32; LADDER_GROUP_SIZE]) -> f32 {
    let mut s = 0.0f32;
    for (&qi, &xi) in q.iter().zip(x) {
        s += (qi as f32) * xi;
    }
    s
}

#[inline(always)]
fn dot_q8_x64_scalar(q: &[u8; LADDER_GROUP_SIZE], x: &[f32; LADDER_GROUP_SIZE]) -> f32 {
    let mut s = 0.0f32;
    for (&qi, &xi) in q.iter().zip(x) {
        s += (qi as i8 as f32) * xi;
    }
    s
}

/// Shared whole-row driver parameterized by the 64-element dot kernel so the AVX2+FMA
/// instantiation inlines unpacking and SIMD accumulation with zero per-group ABI transitions.
#[inline(always)]
fn dot_ladder_row_impl<FQ, FI>(
    tier: QuantTier,
    row_bytes: &[u8],
    x_row: &[f32],
    dot_q8: FQ,
    dot_i8: FI,
) -> f32
where
    FQ: Fn(&[u8; LADDER_GROUP_SIZE], &[f32; LADDER_GROUP_SIZE]) -> f32,
    FI: Fn(&[i8; LADDER_GROUP_SIZE], &[f32; LADDER_GROUP_SIZE]) -> f32,
{
    let mut sum = 0.0f32;
    match tier {
        QuantTier::Q8G64 => {
            for (blk, xg) in row_bytes
                .as_chunks::<66>()
                .0
                .iter()
                .zip(x_row.as_chunks::<LADDER_GROUP_SIZE>().0)
            {
                let scale = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                if !scale.is_finite() {
                    continue;
                }
                if let Some(q) = blk[2..].first_chunk::<LADDER_GROUP_SIZE>() {
                    sum += dot_q8(q, xg) * (scale / 127.0);
                }
            }
        }
        QuantTier::Q6G64 => {
            for (blk, xg) in row_bytes
                .as_chunks::<50>()
                .0
                .iter()
                .zip(x_row.as_chunks::<LADDER_GROUP_SIZE>().0)
            {
                let scale = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                if !scale.is_finite() {
                    continue;
                }
                if let Some(data) = blk[2..].first_chunk::<48>() {
                    let q = unpack_q6_g64(data);
                    sum += dot_i8(&q, xg) * (scale / 31.0);
                }
            }
        }
        QuantTier::Q5G64 => {
            for (blk, xg) in row_bytes
                .as_chunks::<42>()
                .0
                .iter()
                .zip(x_row.as_chunks::<LADDER_GROUP_SIZE>().0)
            {
                let scale = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                if !scale.is_finite() {
                    continue;
                }
                if let Some(data) = blk[2..].first_chunk::<40>() {
                    let q = unpack_q5_g64(data);
                    sum += dot_i8(&q, xg) * (scale / 15.0);
                }
            }
        }
        _ => {}
    }
    sum
}

fn dot_ladder_row_scalar(tier: QuantTier, row_bytes: &[u8], x_row: &[f32]) -> f32 {
    dot_ladder_row_impl(tier, row_bytes, x_row, dot_q8_x64_scalar, dot_i8_x64_scalar)
}

/// Whole-row AVX2+FMA entry point (one feature-check transition per row instead of per group).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_ladder_row_avx2(tier: QuantTier, row_bytes: &[u8], x_row: &[f32]) -> f32 {
    dot_ladder_row_impl(
        tier,
        row_bytes,
        x_row,
        |q, x| {
            // SAFETY: AVX2+FMA guaranteed by caller; `[u8; 64]`/`[f32; 64]` guarantee 64 readable elements (no alignment required).
            unsafe { dot_i8_ptr_x64_avx2(q.as_ptr() as *const i8, x.as_ptr()) }
        },
        |q, x| {
            // SAFETY: AVX2+FMA guaranteed by caller; `[i8; 64]`/`[f32; 64]` guarantee 64 readable elements (no alignment required).
            unsafe { dot_i8_ptr_x64_avx2(q.as_ptr(), x.as_ptr()) }
        },
    )
}

/// Computes `sum(q[0..64] as f32 * x[0..64])` using AVX2+FMA (4 accumulators × 2 steps × 8 lanes).
/// No alignment is required for either `q` or `x`.
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `q` readable for 64 initialized `i8` bytes, and `x` readable for 64 initialized `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_i8_ptr_x64_avx2(q: *const i8, x: *const f32) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        macro_rules! step {
            ($off:expr, $acc:ident) => {{
                let qi = _mm256_cvtepi8_epi32(_mm_loadl_epi64(q.add($off) as *const __m128i));
                let qf = _mm256_cvtepi32_ps(qi);
                let xv = _mm256_loadu_ps(x.add($off));
                $acc = _mm256_fmadd_ps(qf, xv, $acc);
            }};
        }
        step!(0, a0);
        step!(8, a1);
        step!(16, a2);
        step!(24, a3);
        step!(32, a0);
        step!(40, a1);
        step!(48, a2);
        step!(56, a3);
        let sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        let s = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }
}

/// Computes 4 consecutive `Q8_G64`/`Q6_G64`/`Q5_G64` rows simultaneously with AVX2+FMA,
/// loading each 64-element activation group into 8 YMM registers once across all 4 rows.
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `rows_bytes.len() >= 4 * row_stride`,
/// `row_stride == gpr * tier.block_bytes()`, and `x.len() >= gpr * 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_ladder_4rows_avx2(
    tier: QuantTier,
    rows_bytes: &[u8],
    row_stride: usize,
    gpr: usize,
    x: &[f32],
    out4: &mut [f32; 4],
) {
    unsafe {
        use std::arch::x86_64::*;
        let bpb = tier.block_bytes();
        let inv_div = match tier {
            QuantTier::Q8G64 => 1.0 / 127.0,
            QuantTier::Q6G64 => 1.0 / 31.0,
            QuantTier::Q5G64 => 1.0 / 15.0,
            _ => return,
        };
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let base_ptr = rows_bytes.as_ptr();
        let xp = x.as_ptr();

        for g in 0..gpr {
            let xgp = xp.add(g * LADDER_GROUP_SIZE);
            let x0 = _mm256_loadu_ps(xgp);
            let x1 = _mm256_loadu_ps(xgp.add(8));
            let x2 = _mm256_loadu_ps(xgp.add(16));
            let x3 = _mm256_loadu_ps(xgp.add(24));
            let x4 = _mm256_loadu_ps(xgp.add(32));
            let x5 = _mm256_loadu_ps(xgp.add(40));
            let x6 = _mm256_loadu_ps(xgp.add(48));
            let x7 = _mm256_loadu_ps(xgp.add(56));

            let acc_row = |r: usize| -> f32 {
                let blk_ptr = base_ptr.add(r * row_stride + g * bpb);
                let scale_bits = u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]);
                let scale = f16_bits_to_f32(scale_bits);
                if !scale.is_finite() {
                    return 0.0;
                }
                let q_arr: [i8; LADDER_GROUP_SIZE];
                let q_ptr: *const i8 = match tier {
                    QuantTier::Q8G64 => blk_ptr.add(2) as *const i8,
                    QuantTier::Q6G64 => {
                        let data = &*(blk_ptr.add(2) as *const [u8; 48]);
                        q_arr = unpack_q6_g64(data);
                        q_arr.as_ptr()
                    }
                    QuantTier::Q5G64 => {
                        let data = &*(blk_ptr.add(2) as *const [u8; 40]);
                        q_arr = unpack_q5_g64(data);
                        q_arr.as_ptr()
                    }
                    _ => return 0.0,
                };
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                macro_rules! fma_step {
                    ($off:expr, $xv:ident, $acc:ident) => {{
                        let qi = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            q_ptr.add($off) as *const __m128i
                        ));
                        $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(qi), $xv, $acc);
                    }};
                }
                fma_step!(0, x0, a0);
                fma_step!(8, x1, a1);
                fma_step!(16, x2, a0);
                fma_step!(24, x3, a1);
                fma_step!(32, x4, a0);
                fma_step!(40, x5, a1);
                fma_step!(48, x6, a0);
                fma_step!(56, x7, a1);
                let sum = _mm256_add_ps(a0, a1);
                let sv = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
                let sv = _mm_add_ps(sv, _mm_movehl_ps(sv, sv));
                let sv = _mm_add_ss(sv, _mm_shuffle_ps(sv, sv, 1));
                _mm_cvtss_f32(sv) * (scale * inv_div)
            };

            s0 += acc_row(0);
            s1 += acc_row(1);
            s2 += acc_row(2);
            s3 += acc_row(3);
        }
        *out4 = [s0, s1, s2, s3];
    }
}

/// Exact-fit bits-per-weight (`bpw`) budget plan filling available VRAM/RAM safely.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExactFitPlan {
    pub bulk_tier: QuantTier,
    pub protected_tier: QuantTier,
    pub effective_bpw: f32,
    pub estimated_weight_mb: u64,
    pub fits_budget: bool,
}

/// Computes the highest-quality `.oktin` quant tier that fits inside `mem_budget_mb - kv_budget_mb`.
/// Assumes ~5% of parameters receive +1 tier protection (embed/lm_head/first+last layers/v,o proj).
pub fn plan_exact_fit_bpw(
    total_params: u64,
    mem_budget_mb: u64,
    kv_budget_mb: u64,
) -> ExactFitPlan {
    let available_mb = mem_budget_mb.saturating_sub(kv_budget_mb);
    let ordered = [
        QuantTier::Q8G64,
        QuantTier::Q6G64,
        QuantTier::Q5G64,
        QuantTier::Q4G64,
        QuantTier::Q3I64,
        QuantTier::Q2I64,
    ];
    for bulk in ordered {
        let protected = bulk.max(QuantTier::Q6G64).max(bulk.upgrade());
        let effective_bpw = bulk.bits_per_weight() * 0.90 + protected.bits_per_weight() * 0.10;
        let bytes = (total_params as f64) * (effective_bpw as f64) / 8.0;
        let est_mb = (bytes / (1024.0 * 1024.0)).ceil() as u64;
        if est_mb <= available_mb {
            return ExactFitPlan {
                bulk_tier: bulk,
                protected_tier: protected,
                effective_bpw,
                estimated_weight_mb: est_mb,
                fits_budget: true,
            };
        }
    }
    let fallback = QuantTier::Q2I64;
    let protected = QuantTier::Q6G64;
    let effective_bpw = fallback.bits_per_weight() * 0.90 + protected.bits_per_weight() * 0.10;
    let est_mb =
        ((total_params as f64) * (effective_bpw as f64) / 8.0 / (1024.0 * 1024.0)).ceil() as u64;
    ExactFitPlan {
        bulk_tier: fallback,
        protected_tier: protected,
        effective_bpw,
        estimated_weight_mb: est_mb,
        fits_budget: false,
    }
}

/// Weight quantization fidelity metrics accumulated in `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightFidelityReport {
    pub rmse: f32,
    pub sqnr_db: f32,
    pub cosine_sim: f32,
    pub max_abs_err: f32,
}

/// Evaluates weight reconstruction fidelity between reference and dequantized 64-element blocks.
pub fn eval_weight_fidelity(
    ref_blocks: &[[f32; LADDER_GROUP_SIZE]],
    rec_blocks: &[[f32; LADDER_GROUP_SIZE]],
) -> WeightFidelityReport {
    let n_blocks = ref_blocks.len().min(rec_blocks.len());
    if n_blocks == 0 {
        return WeightFidelityReport {
            rmse: 0.0,
            sqnr_db: 120.0,
            cosine_sim: 1.0,
            max_abs_err: 0.0,
        };
    }
    let mut signal_energy = 0.0f64;
    let mut rec_energy = 0.0f64;
    let mut noise_energy = 0.0f64;
    let mut dot = 0.0f64;
    let mut max_abs_err = 0.0f64;
    let mut count = 0usize;
    for (rb, qb) in ref_blocks.iter().zip(rec_blocks.iter()).take(n_blocks) {
        for (&a, &b) in rb.iter().zip(qb.iter()) {
            let af = a as f64;
            let bf = b as f64;
            let diff = af - bf;
            signal_energy += af * af;
            rec_energy += bf * bf;
            noise_energy += diff * diff;
            dot += af * bf;
            max_abs_err = max_abs_err.max(diff.abs());
            count += 1;
        }
    }
    let rmse = (noise_energy / count.max(1) as f64).sqrt() as f32;
    let sqnr_db = if noise_energy <= 1e-30 {
        120.0
    } else {
        (10.0 * (signal_energy.max(1e-30) / noise_energy).log10()) as f32
    };
    let cosine_sim = if signal_energy > 0.0 && rec_energy > 0.0 {
        (dot / (signal_energy * rec_energy).sqrt()) as f32
    } else {
        1.0
    };
    WeightFidelityReport {
        rmse,
        sqnr_db,
        cosine_sim,
        max_abs_err: max_abs_err as f32,
    }
}

/// Honest KL-divergence and agreement metrics comparing candidate logits vs reference (`BF16`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlReport {
    pub mean_kld: f32,
    pub max_kld: f32,
    pub top1_agree: f32,
    pub ppl_ratio: f32,
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits
        .iter()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    if !max_v.is_finite() {
        let u = 1.0 / logits.len().max(1) as f32;
        return vec![u; logits.len()];
    }
    let exps: Vec<f32> = logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (v - max_v).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Computes `KL(P_ref || P_cand)`, top-1 agreement, and perplexity ratio across logit rows.
pub fn eval_kl_divergence(ref_rows: &[&[f32]], cand_rows: &[&[f32]]) -> KlReport {
    let n = ref_rows.len().min(cand_rows.len());
    if n == 0 {
        return KlReport {
            mean_kld: 0.0,
            max_kld: 0.0,
            top1_agree: 1.0,
            ppl_ratio: 1.0,
        };
    }
    let mut sum_kld = 0.0f32;
    let mut max_kld = 0.0f32;
    let mut agree = 0usize;
    for (r, c) in ref_rows.iter().zip(cand_rows.iter()).take(n) {
        let p = softmax(r);
        let q = softmax(c);
        let mut kld = 0.0f32;
        for (&pi, &qi) in p.iter().zip(q.iter()) {
            if pi > 1e-12 {
                kld += pi * (pi / qi.max(1e-12)).ln();
            }
        }
        let kld = kld.max(0.0);
        sum_kld += kld;
        max_kld = max_kld.max(kld);
        if argmax(r) == argmax(c) {
            agree += 1;
        }
    }
    let mean_kld = sum_kld / n as f32;
    KlReport {
        mean_kld,
        max_kld,
        top1_agree: agree as f32 / n as f32,
        ppl_ratio: mean_kld.exp(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quant_ladder_roundtrip_and_monotonic_error() {
        let mut src = [0.0f32; LADDER_GROUP_SIZE];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = ((i as f32) / 31.5 - 1.0) * 0.9;
        }
        let rmse = |tier: QuantTier| -> f32 {
            let blk = quantize_block(tier, &src);
            assert_eq!(blk.len(), tier.block_bytes());
            let rec = dequantize_block(tier, &blk).expect("dequant");
            let mse = src
                .iter()
                .zip(rec.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / LADDER_GROUP_SIZE as f32;
            mse.sqrt()
        };

        let e8 = rmse(QuantTier::Q8G64);
        let e6 = rmse(QuantTier::Q6G64);
        let e5 = rmse(QuantTier::Q5G64);
        let e4 = rmse(QuantTier::Q4G64);
        let e4i = rmse(QuantTier::Q4I64);
        let e3 = rmse(QuantTier::Q3I64);
        let e2 = rmse(QuantTier::Q2I64);
        assert!(e8 < e6 && e6 < e5 && e5 < e4 && e4 < e3 && e3 < e2);
        assert!(e4i < 0.15);
    }

    #[test]
    fn test_mixed_precision_topology_rules() {
        assert_eq!(
            QuantTier::for_tensor("model.embed_tokens.weight", QuantTier::Q4G64, 36),
            QuantTier::Q6G64
        );
        assert_eq!(
            QuantTier::for_tensor("lm_head.weight", QuantTier::Q4G64, 36),
            QuantTier::Q6G64
        );
        assert_eq!(
            QuantTier::for_tensor("model.layers.0.mlp.gate_proj.weight", QuantTier::Q4G64, 36),
            QuantTier::Q5G64
        );
        assert_eq!(
            QuantTier::for_tensor("model.layers.35.mlp.up_proj.weight", QuantTier::Q4G64, 36),
            QuantTier::Q5G64
        );
        assert_eq!(
            QuantTier::for_tensor(
                "model.layers.10.self_attn.v_proj.weight",
                QuantTier::Q4G64,
                36
            ),
            QuantTier::Q5G64
        );
        assert_eq!(
            QuantTier::for_tensor("model.layers.10.mlp.gate_proj.weight", QuantTier::Q4G64, 36),
            QuantTier::Q4G64
        );
    }

    #[test]
    fn test_eval_kl_divergence() {
        let r = [1.0f32, 2.0, 5.0, 0.5];
        let same = eval_kl_divergence(&[&r], &[&r]);
        assert!(same.mean_kld.abs() < 1e-5);
        assert_eq!(same.top1_agree, 1.0);
        assert!((same.ppl_ratio - 1.0).abs() < 1e-4);

        let shifted = [1.0f32, 4.8, 2.0, 0.5];
        let diff = eval_kl_divergence(&[&r], &[&shifted]);
        assert!(diff.mean_kld > 0.5);
        assert_eq!(diff.top1_agree, 0.0);
    }

    #[test]
    fn test_quant_ladder_non_finite_and_zero_safety() {
        let mut weird = [0.0f32; LADDER_GROUP_SIZE];
        weird[0] = f32::NAN;
        weird[1] = f32::INFINITY;
        weird[2] = f32::NEG_INFINITY;
        weird[3] = 1e-40;
        for tier in [
            QuantTier::Q2I64,
            QuantTier::Q3I64,
            QuantTier::Q4I64,
            QuantTier::Q4G64,
            QuantTier::Q5G64,
            QuantTier::Q6G64,
            QuantTier::Q8G64,
        ] {
            let blk = quantize_block(tier, &weird);
            let rec = dequantize_block(tier, &blk).expect("dequant");
            assert!(rec.iter().all(|v| v.is_finite()));
        }
        let zeros = [0.0f32; LADDER_GROUP_SIZE];
        let zblk = quantize_block(QuantTier::Q4G64, &zeros);
        let zrec = dequantize_block(QuantTier::Q4G64, &zblk).expect("dequant zeros");
        assert!(zrec.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_exact_fit_bpw_planner() {
        // 3.09B model on 4 GB GPU (3177 MB usable, 128 MB KV): fits Q6_G64 with protected Q8_G64.
        let p3b = plan_exact_fit_bpw(3_090_000_000, 3177, 128);
        assert!(p3b.fits_budget);
        assert!(p3b.bulk_tier >= QuantTier::Q4G64);
        assert!(p3b.effective_bpw >= p3b.bulk_tier.bits_per_weight());

        // 3.09B model on 16 GB GPU: should pick Q8_G64 gold tier.
        let p16g = plan_exact_fit_bpw(3_090_000_000, 14_000, 512);
        assert!(p16g.fits_budget);
        assert_eq!(p16g.bulk_tier, QuantTier::Q8G64);

        // 7.6B model on 1.5 GB budget: honestly reports fits_budget = false.
        let tight = plan_exact_fit_bpw(7_600_000_000, 1500, 128);
        assert!(!tight.fits_budget);
        assert_eq!(tight.bulk_tier, QuantTier::Q2I64);
    }

    #[test]
    fn test_ladder_matrix_matvec_all_tiers() {
        let out_dim = 4usize;
        let in_dim = 128usize;
        let mut f32_w = Vec::with_capacity(out_dim * in_dim);
        let mut bf16_raw = Vec::with_capacity(out_dim * in_dim * 2);
        for i in 0..(out_dim * in_dim) {
            let v = ((i as f32) * 0.13).sin() * 0.8;
            let bits = v.to_bits() & 0xFFFF_0000;
            f32_w.push(f32::from_bits(bits));
            bf16_raw.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
        }
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.07).cos()).collect();
        let ref_dot: Vec<f32> = (0..out_dim)
            .map(|r| {
                f32_w[r * in_dim..(r + 1) * in_dim]
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect();

        let err_for = |tier: QuantTier| -> (f32, f32) {
            let m = LadderMatrix::from_bf16_bytes(tier, &bf16_raw, out_dim, in_dim).expect("mat");
            assert_eq!(
                m.memory_bytes(),
                out_dim * (in_dim / 64) * tier.block_bytes()
            );
            let mut row_buf = vec![0.0f32; in_dim];
            m.dequant_row(0, &mut row_buf);
            assert!(row_buf.iter().all(|v| v.is_finite()));
            let row_mse: f64 = row_buf
                .iter()
                .zip(f32_w[..in_dim].iter())
                .map(|(&a, &b)| {
                    let d = (a - b) as f64;
                    d * d
                })
                .sum();
            let row_rmse = (row_mse / in_dim as f64).sqrt() as f32;
            let mut max_err = 0.0f32;
            for (r, &ref_v) in ref_dot.iter().enumerate() {
                let got = m.dot_row(r, &x);
                assert!(got.is_finite());
                max_err = max_err.max((got - ref_v).abs());
            }
            (max_err, row_rmse)
        };

        let (e8, r8) = err_for(QuantTier::Q8G64);
        let (e6, r6) = err_for(QuantTier::Q6G64);
        let (e5, r5) = err_for(QuantTier::Q5G64);
        let (e4, r4) = err_for(QuantTier::Q4G64);
        let (e4i, _) = err_for(QuantTier::Q4I64);
        let (e3, r3) = err_for(QuantTier::Q3I64);
        let (e2, r2) = err_for(QuantTier::Q2I64);
        assert!(
            e8 < 0.05 && e6 < 0.2 && e5 < 0.4 && e4 < 0.8 && e4i < 1.2 && e3 < 1.5 && e2 < 2.0,
            "e8={e8} e6={e6} e5={e5} e4={e4} e4i={e4i} e3={e3} e2={e2}"
        );
        assert!(
            r8 < r6 && r6 < r5 && r5 < r4 && r4 < r3 && r3 < r2,
            "r8={r8} r6={r6} r5={r5} r4={r4} r3={r3} r2={r2}"
        );
    }

    #[test]
    fn test_f16_round_to_nearest_even_and_subnormals() {
        // Subnormals must be preserved (not flushed to zero).
        for &v in &[1e-5f32, 1e-6f32, 5.96e-8f32] {
            let bits = f32_to_f16_bits(v);
            assert_ne!(bits & 0x7FFF, 0, "subnormal {v} flushed to zero");
            let rt = f16_bits_to_f32(bits);
            assert!((rt - v).abs() < 1e-6);
        }
        // Round-to-nearest-even must beat truncation on values near upper midpoint.
        let near_up = 1.0 + (1.0 / 1024.0) * 0.75;
        let rt_up = f16_bits_to_f32(f32_to_f16_bits(near_up));
        assert!((rt_up - (1.0 + 1.0 / 1024.0)).abs() < 1e-7);

        // Inf and NaN round-trip cleanly.
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NEG_INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn test_weight_fidelity_sqnr_monotonic() {
        let mut src = [0.0f32; LADDER_GROUP_SIZE];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = ((i as f32) / 31.5 - 1.0) * 0.9;
        }
        let sqnr = |tier: QuantTier| -> f32 {
            let blk = quantize_block(tier, &src);
            let rec = dequantize_block(tier, &blk).expect("dequant");
            eval_weight_fidelity(&[src], &[rec]).sqnr_db
        };
        let s8 = sqnr(QuantTier::Q8G64);
        let s6 = sqnr(QuantTier::Q6G64);
        let s5 = sqnr(QuantTier::Q5G64);
        let s4 = sqnr(QuantTier::Q4G64);
        let s3 = sqnr(QuantTier::Q3I64);
        let s2 = sqnr(QuantTier::Q2I64);
        assert!(s8 > s6 && s6 > s5 && s5 > s4 && s4 > s3 && s3 > s2);
    }

    #[test]
    fn test_all_zero_blocks_reconstruct_exact_zero_all_tiers() {
        let zeros = [0.0f32; LADDER_GROUP_SIZE];
        for tier in [
            QuantTier::Q8G64,
            QuantTier::Q6G64,
            QuantTier::Q5G64,
            QuantTier::Q4G64,
            QuantTier::Q4I64,
            QuantTier::Q3I64,
            QuantTier::Q2I64,
        ] {
            let blk = quantize_block(tier, &zeros);
            assert_eq!(blk.len(), tier.block_bytes());
            let rec = dequantize_block(tier, &blk).expect("dequant zero");
            for (i, &v) in rec.iter().enumerate() {
                assert_eq!(v, 0.0, "{tier:?}[{i}] = {v}, expected exact 0.0");
            }
        }
    }

    #[test]
    fn test_ladder_q5_q6_q8_simd_matches_dequant_and_scalar() {
        let mut seed = 0x9E37_79B9u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
        };
        let (out_dim, in_dim) = (6usize, 256usize);
        let bf16_raw: Vec<u8> = (0..out_dim * in_dim)
            .flat_map(|_| ((next().to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let x: Vec<f32> = (0..in_dim).map(|_| next()).collect();

        for tier in [QuantTier::Q8G64, QuantTier::Q6G64, QuantTier::Q5G64] {
            let mut m = LadderMatrix::from_bf16_bytes(tier, &bf16_raw, out_dim, in_dim).unwrap();
            let bpb = tier.block_bytes();
            let gpr = in_dim / LADDER_GROUP_SIZE;
            // Inject NaN, +Inf, and -Inf scale blocks in row 1 (leaving group 3 intact).
            let nan_f16 = f32_to_f16_bits(f32::NAN).to_le_bytes();
            let pinf_f16 = f32_to_f16_bits(f32::INFINITY).to_le_bytes();
            let ninf_f16 = f32_to_f16_bits(f32::NEG_INFINITY).to_le_bytes();
            let r1_base = gpr * bpb;
            m.blocks[r1_base..r1_base + 2].copy_from_slice(&nan_f16);
            m.blocks[r1_base + bpb..r1_base + bpb + 2].copy_from_slice(&pinf_f16);
            m.blocks[r1_base + 2 * bpb..r1_base + 2 * bpb + 2].copy_from_slice(&ninf_f16);
            // Dedicated all-subnormal f16 scale (0x0001) row 2 so FTZ is not masked by normal groups.
            let r2_base = 2 * gpr * bpb;
            for g in 0..gpr {
                m.blocks[r2_base + g * bpb..r2_base + g * bpb + 2]
                    .copy_from_slice(&1u16.to_le_bytes());
            }

            let mut row_buf = vec![0.0f32; in_dim];
            for r in 0..out_dim {
                m.dequant_row(r, &mut row_buf);
                let ref_dot: f32 = row_buf.iter().zip(&x).map(|(&a, &b)| a * b).sum();
                let got = m.dot_row(r, &x);
                let row_bytes = &m.blocks[r * gpr * bpb..(r + 1) * gpr * bpb];
                let scalar_got = dot_ladder_row_scalar(tier, row_bytes, &x);
                if r == 1 || r == 2 {
                    assert!(ref_dot.abs() > 0.0, "{tier:?} row {r} unexpectedly zero");
                }
                assert!(got.is_finite(), "{tier:?} row={r} non-finite");
                let tol = if r == 2 {
                    1e-3 * ref_dot.abs()
                } else {
                    1e-3 * (1.0 + ref_dot.abs())
                };
                assert!(
                    (got - ref_dot).abs() <= tol,
                    "{tier:?} row={r}: got={got} ref={ref_dot}"
                );
                assert!(
                    (got - scalar_got).abs() <= tol,
                    "{tier:?} row={r}: got={got} scalar={scalar_got}"
                );
            }
            // Zero block row produces exact 0.0 on both scalar and AVX2 paths.
            let zero_row = vec![0u8; gpr * bpb];
            assert_eq!(dot_ladder_row_scalar(tier, &zero_row, &x), 0.0);
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2+FMA verified above; `zero_row` has `gpr * bpb` bytes.
                assert_eq!(unsafe { dot_ladder_row_avx2(tier, &zero_row, &x) }, 0.0);
            }
        }

        // Raw bit-bleed unpack checks (0x00, 0xFF, 0xAA, 0x55) with independent literal expectations.
        for pat in [0x00u8, 0xFF, 0xAA, 0x55] {
            let mut b6 = [pat; 50];
            b6[0..2].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
            let q6 = unpack_q6_g64((&b6[2..50]).try_into().unwrap());
            let expect_q6 = match pat {
                0x00 => -32i8,
                0xFF => 31,
                0xAA => 10,
                0x55 => -11,
                _ => unreachable!(),
            };
            assert!(q6.iter().all(|&v| v == expect_q6), "q6 pat={pat:#x}");

            let mut b5 = [pat; 42];
            b5[0..2].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
            let q5 = unpack_q5_g64((&b5[2..42]).try_into().unwrap());
            let (exp_even, exp_odd) = match pat {
                0x00 => (-16i8, -16i8),
                0xFF => (15, 15),
                0xAA => (-6, 10),
                0x55 => (5, -11),
                _ => unreachable!(),
            };
            for (i, &v) in q5.iter().enumerate() {
                let want = if i % 2 == 0 { exp_even } else { exp_odd };
                assert_eq!(v, want, "q5 pat={pat:#x} i={i}");
            }
        }

        // Direct AVX2 kernel parity including explicit i8::MIN (-128) and i8::MAX (127).
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            let mut q = [0i8; LADDER_GROUP_SIZE];
            let mut xv = [0.0f32; LADDER_GROUP_SIZE];
            for i in 0..LADDER_GROUP_SIZE {
                q[i] = (-127i32 + (i as i32) * 4) as i8;
                xv[i] = next();
            }
            q[0] = i8::MIN;
            q[LADDER_GROUP_SIZE - 1] = i8::MAX;
            let ref_s = dot_i8_x64_scalar(&q, &xv);
            // SAFETY: AVX2+FMA verified above; arrays have exact length 64.
            let got = unsafe { dot_i8_ptr_x64_avx2(q.as_ptr(), xv.as_ptr()) };
            assert!(
                (got - ref_s).abs() <= 1e-3 * (1.0 + ref_s.abs()),
                "avx2={got} scalar={ref_s}"
            );
        }
    }

    #[test]
    fn test_ladder_dot_rows_4_parity() {
        let mut state: u64 = 0x517c_c1b7_2722_0a95;
        let mut next = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / ((1u64 << 31) as f32);
            u * 2.0 - 1.0
        };
        let (rows, cols) = (8usize, 128usize);
        let mut raw = Vec::with_capacity(rows * cols * 2);
        for _ in 0..rows * cols {
            raw.extend_from_slice(&crate::quant::f32_to_bf16_bits(next()).to_le_bytes());
        }
        let x: Vec<f32> = (0..cols).map(|_| next()).collect();
        for tier in [
            QuantTier::Q8G64,
            QuantTier::Q6G64,
            QuantTier::Q5G64,
            QuantTier::Q4I64,
        ] {
            let m = LadderMatrix::from_bf16_bytes(tier, &raw, rows, cols).unwrap();
            for r0 in [0usize, 4usize] {
                let mut out4 = [0.0f32; 4];
                m.dot_rows_4(r0, &x, &mut out4);
                for (k, &got) in out4.iter().enumerate() {
                    let expected = m.dot_row(r0 + k, &x);
                    assert!(
                        (got - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                        "dot_rows_4 mismatch for {tier:?} row {}: got={got} expected={expected}",
                        r0 + k
                    );
                }
            }
        }
    }
}
