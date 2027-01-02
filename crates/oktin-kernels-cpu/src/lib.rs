pub const Q4_GROUP_SIZE: usize = 64;

#[derive(Clone, Copy)]
pub struct Q4MatrixView<'a> {
    pub packed: &'a [u8],
    pub scales: &'a [f32],
    pub in_dim: usize,
    pub out_dim: usize,
    pub tiled_4row: bool,
    pub tiled_16row: bool,
}

impl Q4MatrixView<'_> {
    #[inline(always)]
    pub fn is_tiled_row(&self, r: usize) -> bool {
        self.tiled_4row && self.in_dim > 0 && r < (self.out_dim & !3)
    }

    #[inline(always)]
    pub fn is_tiled16_row(&self, r: usize) -> bool {
        self.tiled_16row && self.in_dim > 0 && r < (self.out_dim & !15)
    }
}

#[derive(Clone, Copy)]
pub struct Q8InputView<'a> {
    pub q8_eo: &'a [i8],
    pub q8_scales: &'a [f32],
    pub q8_bias: &'a [f32],
}

#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub mod bf16;
pub mod elem;
pub mod q4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_conversion_smoke() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xBF80), -1.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_bf16_and_rmsnorm_smoke() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let x: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let w = vec![1.0f32; 16];
        let mut dst = vec![0.0f32; 16];
        let mut row = Vec::with_capacity(32);
        for &v in &x {
            let bits = (v.to_bits() >> 16) as u16;
            row.extend_from_slice(&bits.to_le_bytes());
        }
        let ref_dot: f32 = x
            .iter()
            .enumerate()
            .map(|(i, &v)| bf16_to_f32(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]])) * v)
            .sum();
        let avx_dot = unsafe { bf16::dot_bf16_f32_avx2(&row, &x) };
        assert!((avx_dot - ref_dot).abs() < 1e-5);

        let sum_sq = unsafe { elem::sum_sq_f64_avx2(&x) };
        let ref_sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((sum_sq - ref_sq).abs() < 1e-6);

        let inv = (1.0 / (sum_sq / 16.0 + 1e-5).sqrt()) as f32;
        unsafe { elem::rmsnorm_scale_avx2(&x, &w, inv, &mut dst) };
        for i in 0..16 {
            assert!((dst[i] - x[i] * inv).abs() < 1e-6);
        }
    }

    #[test]
    fn rmsnorm_unit_offset_grouped_matches_f64_oracle() {
        let src: Vec<f32> = (0..16).map(|i| (i as f32) * 0.3 - 2.0).collect();
        let weight: Vec<f32> = (0..16).map(|i| (i as f32) * 0.05 - 0.25).collect();
        let eps = 1e-6f32;
        let mut dst = vec![0.0f32; 16];
        elem::rmsnorm_unit_offset_grouped_f32(&mut dst, &src, &weight, 8, eps);
        for g in 0..2 {
            let base = g * 8;
            let mean_sq: f64 = src[base..base + 8]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                / 8.0;
            let inv = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
            for i in 0..8 {
                let expected = src[base + i] * inv * (1.0 + weight[base + i]);
                assert!(
                    (dst[base + i] - expected).abs() < 1e-6,
                    "mismatch at {}: got {}, expected {}",
                    base + i,
                    dst[base + i],
                    expected
                );
            }
        }
    }
}
