//! Resident CPU inference engine (`Q4_G64` or BF16 weights held in RAM).
//!
//! Shared by two execution modes:
//! - **CPU-only** (`oktin up --device cpu --quant q4`): every layer, the embedding table and the
//!   LM head run here through [`CpuResidentEngine`].
//! - **Hybrid CPU+GPU** (`--device hybrid`): the CUDA engine runs the first N layers in VRAM and
//!   hands the hidden state to [`forward_layers`] for the overflow layers kept in RAM.
//!
//! Performance design (found by profiling the earlier hybrid path, see
//! `docs/benchmarks/bottleneck-analysis-v0.1.md`):
//! - one persistent work-stealing pool (no `std::thread` spawn per matrix-vector product);
//! - explicit AVX2/FMA `Q4_G64` dot kernel over a de-interleaved activation vector;
//! - batched prefill: every weight row is read from RAM once per prompt chunk, not once per token;
//! - head-major, pre-reserved KV cache per layer and a pre-computed RoPE frequency table.

use oktin_loader::{AdviceHint, ModelFormatLoader};
use oktin_quant::quant::{Q4_GROUP_SIZE, Q4Matrix, dot_q4_g64_row};
use oktin_quant::quant_ladder::{LadderMatrix, QuantTier};
use rayon::prelude::*;
use std::sync::OnceLock;

mod cpu_pool;
pub(crate) use cpu_pool::*;
pub use cpu_pool::{SamplingConfig, cpu_threads, f32_to_bf16_bits, sample_logits};

/// Zero-allocation borrowed view over prepared matmul inputs.
#[derive(Clone, Copy)]
pub struct PreparedInputRef<'a> {
    pub x: &'a [f32],
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    even: &'a [f32],
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    odd: &'a [f32],
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    q8_eo: &'a [i8],
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    q8_scales: &'a [f32],
    #[cfg(target_arch = "x86_64")]
    q8_bias: &'a [f32],
}

/// Reusable backing buffers for zero-allocation single-token input preparation.
#[derive(Default)]
pub(crate) struct PreparedScratch {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    even: Vec<f32>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    odd: Vec<f32>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    q8_eo: Vec<i8>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    q8_scales: Vec<f32>,
    #[cfg(target_arch = "x86_64")]
    q8_bias: Vec<f32>,
}

impl PreparedScratch {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) fn memory_bytes(&self) -> usize {
        #[cfg(target_arch = "x86_64")]
        let bias_bytes = self.q8_bias.capacity() * 4;
        #[cfg(not(target_arch = "x86_64"))]
        let bias_bytes = 0;
        (self.even.capacity() + self.odd.capacity() + self.q8_scales.capacity()) * 4
            + bias_bytes
            + self.q8_eo.capacity()
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub(crate) fn memory_bytes(&self) -> usize {
        0
    }

    pub(crate) fn zeroize_and_clear(&mut self) {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            zeroize_vec_f32(&mut self.even);
            zeroize_vec_f32(&mut self.odd);
            self.q8_eo.resize(self.q8_eo.capacity(), 0);
            for slot in &mut self.q8_eo {
                // SAFETY: `slot` is a valid mutable reference to an initialized `i8`.
                unsafe { std::ptr::write_volatile(slot, 0) };
            }
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
            self.q8_eo.clear();
            zeroize_vec_f32(&mut self.q8_scales);
        }
        #[cfg(target_arch = "x86_64")]
        {
            zeroize_vec_f32(&mut self.q8_bias);
        }
    }

    #[inline]
    pub(crate) fn as_ref<'a>(&'a self, x: &'a [f32]) -> PreparedInputRef<'a> {
        PreparedInputRef {
            x,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            even: &self.even,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            odd: &self.odd,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            q8_eo: &self.q8_eo,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            q8_scales: &self.q8_scales,
            #[cfg(target_arch = "x86_64")]
            q8_bias: &self.q8_bias,
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub(crate) fn fill(&mut self, _x: &[f32], _need_q4_prep: bool) {}

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) fn fill(&mut self, x: &[f32], need_q4_prep: bool) {
        if !need_q4_prep {
            self.even.clear();
            self.odd.clear();
            self.q8_eo.clear();
            self.q8_scales.clear();
            #[cfg(target_arch = "x86_64")]
            self.q8_bias.clear();
            return;
        }

        #[cfg(target_arch = "x86_64")]
        let use_q8 = has_avx512_vnni() || has_avx2_fma();
        #[cfg(target_arch = "aarch64")]
        let use_q8 = has_aarch64_dotprod();

        #[cfg(target_arch = "x86_64")]
        let use_eo = !use_q8 && has_avx512f();
        #[cfg(target_arch = "aarch64")]
        let use_eo = !use_q8 && has_aarch64_neon();

        self.even.clear();
        self.odd.clear();
        if use_eo {
            let half = x.len() / 2;
            self.even.reserve(half);
            self.odd.reserve(half);
            for pair in x.as_chunks::<2>().0 {
                self.even.push(pair[0]);
                self.odd.push(pair[1]);
            }
        }

        if use_q8 {
            let n_groups = x.len() / Q4_GROUP_SIZE;
            self.q8_eo.resize(n_groups * Q4_GROUP_SIZE, 0);
            self.q8_scales.resize(n_groups, 0.0);
            #[cfg(target_arch = "x86_64")]
            self.q8_bias.resize(n_groups, 0.0);
            #[cfg(target_arch = "x86_64")]
            let packed_avx2 = if has_avx2_fma() {
                // SAFETY: AVX2+FMA availability verified; buffers resized to `n_groups * 64` / `n_groups`.
                unsafe {
                    pack_q8_eo_avx2(
                        x,
                        n_groups,
                        &mut self.q8_eo,
                        &mut self.q8_scales,
                        &mut self.q8_bias,
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let packed_avx2 = false;
            if !packed_avx2 {
                for g in 0..n_groups {
                    let base = g * Q4_GROUP_SIZE;
                    let mut max_abs = 0.0f32;
                    for &v in &x[base..base + Q4_GROUP_SIZE] {
                        let a = v.abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                    let (scale, inv_scale) = if max_abs.is_finite()
                        && (Q8_MIN_NORMAL_GROUP..=Q8_MAX_FINITE_GROUP).contains(&max_abs)
                    {
                        (max_abs * (1.0 / 127.0), 127.0 / max_abs)
                    } else {
                        (0.0, 0.0)
                    };
                    #[cfg(target_arch = "x86_64")]
                    let mut sum_q = 0i32;
                    let dst = &mut self.q8_eo[base..base + Q4_GROUP_SIZE];
                    if inv_scale == 0.0 {
                        dst.fill(0);
                    } else {
                        for k in 0..32 {
                            let qe = (x[base + 2 * k] * inv_scale)
                                .round_ties_even()
                                .clamp(-127.0, 127.0) as i8;
                            let qo = (x[base + 2 * k + 1] * inv_scale)
                                .round_ties_even()
                                .clamp(-127.0, 127.0) as i8;
                            dst[k] = qe;
                            dst[32 + k] = qo;
                            #[cfg(target_arch = "x86_64")]
                            {
                                sum_q += (qe as i32) + (qo as i32);
                            }
                        }
                    }
                    self.q8_scales[g] = scale;
                    #[cfg(target_arch = "x86_64")]
                    {
                        self.q8_bias[g] = -8.0 * (sum_q as f32) * scale;
                    }
                }
            }
        } else {
            self.q8_eo.clear();
            self.q8_scales.clear();
            #[cfg(target_arch = "x86_64")]
            self.q8_bias.clear();
        }
    }

    pub(crate) fn prepare<'a>(
        &'a mut self,
        x: &'a [f32],
        need_q4_prep: bool,
    ) -> PreparedInputRef<'a> {
        self.fill(x, need_q4_prep);
        self.as_ref(x)
    }
}

pub struct PreparedInput {
    pub x: Vec<f32>,
    prep: PreparedScratch,
}

impl PreparedInput {
    /// Lightweight wrapper for BF16/Ladder weights: skips even/odd split & Q8 quantization.
    #[inline]
    pub fn new_plain(x: Vec<f32>) -> Self {
        Self {
            x,
            prep: PreparedScratch::default(),
        }
    }

    #[inline]
    pub fn as_ref(&self) -> PreparedInputRef<'_> {
        self.prep.as_ref(&self.x)
    }

    #[inline]
    pub fn new_for(x: Vec<f32>, need_q4_prep: bool) -> Self {
        if need_q4_prep {
            Self::new(x)
        } else {
            Self::new_plain(x)
        }
    }

    pub fn new(x: Vec<f32>) -> Self {
        let mut prep = PreparedScratch::default();
        prep.fill(&x, true);
        Self { x, prep }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx512_vnni() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    })
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx512f() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::arch::is_x86_feature_detected!("avx512f"))
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn has_aarch64_dotprod() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn has_aarch64_neon() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::arch::is_aarch64_feature_detected!("neon"))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_g64_aarch64_dotprod(
    packed: &[u8],
    scales: &[f32],
    q8_eo: &[i8],
    q8_scales: &[f32],
) -> f32 {
    unsafe {
        use std::arch::aarch64::{
            vaddvq_s32, vandq_u8, vdotq_s32, vdupq_n_s8, vdupq_n_s32, vdupq_n_u8, vld1q_s8,
            vld1q_u8, vreinterpretq_s8_u8, vshrq_n_u8, vsubq_s8,
        };
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        let mut total = 0.0f32;
        for (g, (&sw, &sx)) in scales.iter().zip(q8_scales.iter()).enumerate() {
            if sx == 0.0 {
                continue;
            }
            let p_base = g * 32;
            let q_base = g * Q4_GROUP_SIZE;
            let p0 = vld1q_u8(packed.as_ptr().add(p_base));
            let p1 = vld1q_u8(packed.as_ptr().add(p_base + 16));
            let e0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), bias);
            let e1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), bias);
            let o0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p0)), bias);
            let o1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p1)), bias);
            let x_ptr = q8_eo.as_ptr().add(q_base);
            let mut acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, e0, vld1q_s8(x_ptr));
            acc = vdotq_s32(acc, e1, vld1q_s8(x_ptr.add(16)));
            acc = vdotq_s32(acc, o0, vld1q_s8(x_ptr.add(32)));
            acc = vdotq_s32(acc, o1, vld1q_s8(x_ptr.add(48)));
            total += (vaddvq_s32(acc) as f32) * (sw * sx);
        }
        total
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q4_g64_aarch64_neon(packed: &[u8], scales: &[f32], even: &[f32], odd: &[f32]) -> f32 {
    unsafe {
        use std::arch::aarch64::{
            vaddvq_f32, vandq_u8, vcvtq_f32_u32, vdupq_n_f32, vdupq_n_u8, vfmaq_f32, vget_high_u8,
            vget_high_u16, vget_low_u8, vget_low_u16, vld1q_f32, vld1q_u8, vmovl_u8, vmovl_u16,
            vshrq_n_u8, vsubq_f32,
        };
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_f32(8.0);
        let mut total = 0.0f32;
        for (g, &scale) in scales.iter().enumerate() {
            let p_base = g * 32;
            let f_base = g * 32;
            let mut acc = vdupq_n_f32(0.0);
            for half in 0..2 {
                let p = vld1q_u8(packed.as_ptr().add(p_base + half * 16));
                let lo_u8 = vandq_u8(p, mask_lo);
                let hi_u8 = vshrq_n_u8::<4>(p);
                let e_ptr = even.as_ptr().add(f_base + half * 16);
                let o_ptr = odd.as_ptr().add(f_base + half * 16);

                let lo0_16 = vmovl_u8(vget_low_u8(lo_u8));
                let lo1_16 = vmovl_u8(vget_high_u8(lo_u8));
                let hi0_16 = vmovl_u8(vget_low_u8(hi_u8));
                let hi1_16 = vmovl_u8(vget_high_u8(hi_u8));

                let e0 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo0_16))), bias);
                let e1 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo0_16))), bias);
                let e2 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo1_16))), bias);
                let e3 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo1_16))), bias);

                let o0 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi0_16))), bias);
                let o1 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi0_16))), bias);
                let o2 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi1_16))), bias);
                let o3 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi1_16))), bias);

                acc = vfmaq_f32(acc, e0, vld1q_f32(e_ptr));
                acc = vfmaq_f32(acc, e1, vld1q_f32(e_ptr.add(4)));
                acc = vfmaq_f32(acc, e2, vld1q_f32(e_ptr.add(8)));
                acc = vfmaq_f32(acc, e3, vld1q_f32(e_ptr.add(12)));

                acc = vfmaq_f32(acc, o0, vld1q_f32(o_ptr));
                acc = vfmaq_f32(acc, o1, vld1q_f32(o_ptr.add(4)));
                acc = vfmaq_f32(acc, o2, vld1q_f32(o_ptr.add(8)));
                acc = vfmaq_f32(acc, o3, vld1q_f32(o_ptr.add(12)));
            }
            total += vaddvq_f32(acc) * scale;
        }
        total
    }
}

/// Finite activation group magnitude bounds for Q8 packing:
/// - Lower bound (`1e-36`): keeps `127.0 / max_abs` well below `f32::MAX` (prevents `+Inf` / `NaN`).
/// - Upper bound (`1e35`): keeps `q8_bias = -8.0 * sum_q * (max_abs / 127.0)` finite
///   (`|sum_q| <= 64 * 127 = 8128`, so `|q8_bias| <= 512.0 * max_abs <= 5.12e37`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const Q8_MIN_NORMAL_GROUP: f32 = 1e-36;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const Q8_MAX_FINITE_GROUP: f32 = 1e35;

/// Returns a task row count rounded up to a multiple of 4 (for 4-row SIMD tiles and FFN `TILE = 256`).
#[inline]
fn aligned_rows_per_task(out_dim: usize, threads: usize) -> usize {
    (out_dim / (threads.max(1) * 4))
        .max(MIN_ROWS_PER_TASK)
        .next_multiple_of(4)
}

#[inline(always)]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Zero-cost proof that the current CPU supports AVX2+FMA (only constructible via `avx2_fma_token()`).
#[derive(Clone, Copy)]
struct Avx2FmaToken(());

/// Returns `Some(token)` when AVX2+FMA kernels can run on this CPU (delegates to cached `has_avx2_fma`).
#[inline]
fn avx2_fma_token() -> Option<Avx2FmaToken> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return Some(Avx2FmaToken(()));
        }
    }
    None
}

/// Scalar `sum(q[i] * bf16(k[i]))` reference / fallback.
#[inline]
fn bf16_dot_scalar(q: &[f32], k: &[u16]) -> f32 {
    q.iter()
        .zip(k)
        .map(|(&a, &b)| a * bf16_bits_to_f32(b))
        .sum()
}

/// Scalar `o[i] = o[i] * corr + w * bf16(v[i])` reference / fallback.
#[inline]
fn bf16_axpy_scalar(o: &mut [f32], corr: f32, w: f32, v: &[u16]) {
    for (x, &b) in o.iter_mut().zip(v) {
        *x = *x * corr + w * bf16_bits_to_f32(b);
    }
}

/// Single-pass online-softmax attention for one (token, head) over `seq` cached positions.
/// `kcol`/`vcol` are this KV head's contiguous `[pos * hd ..]` bf16 columns.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn attn_head_body<D, A>(
    qh: &[f32],
    kcol: &[u16],
    vcol: &[u16],
    hd: usize,
    seq: usize,
    scale: f32,
    attn_softcap: f32,
    out_h: &mut [f32],
    dot: D,
    axpy: A,
) where
    D: Fn(&[f32], &[u16]) -> f32,
    A: Fn(&mut [f32], f32, f32, &[u16]),
{
    let mut max_s = f32::NEG_INFINITY;
    let mut sum_exp = 0.0f32;
    for p in 0..seq {
        let kh = &kcol[p * hd..(p + 1) * hd];
        let vh = &vcol[p * hd..(p + 1) * hd];
        let mut s = dot(qh, kh) * scale;
        if attn_softcap > 0.0 {
            s = softcap(s, attn_softcap);
        }
        if !s.is_finite() {
            continue;
        }
        if s > max_s {
            let corr = if max_s.is_finite() {
                (max_s - s).exp()
            } else {
                0.0
            };
            sum_exp = sum_exp * corr + 1.0;
            axpy(out_h, corr, 1.0, vh);
            max_s = s;
        } else {
            let w = (s - max_s).exp();
            sum_exp += w;
            axpy(out_h, 1.0, w, vh);
        }
    }
    let inv = 1.0 / sum_exp.max(1e-12);
    for o in out_h.iter_mut() {
        *o *= inv;
    }
}

/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attn_head_avx2(
    qh: &[f32],
    kcol: &[u16],
    vcol: &[u16],
    hd: usize,
    seq: usize,
    scale: f32,
    attn_softcap: f32,
    out_h: &mut [f32],
) {
    // SAFETY: AVX2+FMA guaranteed by the caller; kernels bound themselves to `min(len)`.
    attn_head_body(
        qh,
        kcol,
        vcol,
        hd,
        seq,
        scale,
        attn_softcap,
        out_h,
        |a, b| unsafe { bf16_dot_f32_avx2(a, b) },
        |o, c, w, v| unsafe { bf16_scale_axpy_avx2(o, c, w, v) },
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn attn_head(
    avx2: Option<Avx2FmaToken>,
    qh: &[f32],
    kcol: &[u16],
    vcol: &[u16],
    hd: usize,
    seq: usize,
    scale: f32,
    attn_softcap: f32,
    out_h: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if avx2.is_some() {
        // SAFETY: `Avx2FmaToken` is only constructed after `has_avx2_fma()` verified AVX2+FMA.
        unsafe { attn_head_avx2(qh, kcol, vcol, hd, seq, scale, attn_softcap, out_h) };
        return;
    }
    let _ = avx2;
    attn_head_body(
        qh,
        kcol,
        vcol,
        hd,
        seq,
        scale,
        attn_softcap,
        out_h,
        bf16_dot_scalar,
        bf16_axpy_scalar,
    );
}

/// Head-major bf16 KV cache: one growable `Vec<u16>` per KV head, positions contiguous.
#[derive(Default)]
struct HeadMajorKv {
    k: Vec<Vec<u16>>,
    v: Vec<Vec<u16>>,
    head_dim: usize,
}

impl HeadMajorKv {
    /// Ensures `n_kv` heads of width `head_dim`; a shape change discards stale contents.
    fn ensure(&mut self, n_kv: usize, head_dim: usize, max_seq: usize) {
        if self.k.len() != n_kv || self.head_dim != head_dim {
            self.k = (0..n_kv).map(|_| Vec::new()).collect();
            self.v = (0..n_kv).map(|_| Vec::new()).collect();
            self.head_dim = head_dim;
        }
        if self.k.first().is_some_and(|c| c.capacity() == 0) {
            let init_seq = max_seq.min(256);
            for c in self.k.iter_mut().chain(self.v.iter_mut()) {
                c.reserve(init_seq * head_dim);
            }
        }
    }

    /// Appends `t` tokens of `[t, n_kv * head_dim]` f32 K/V rows.
    fn append(&mut self, t: usize, kvd: usize, k: &[f32], v: &[f32]) {
        let hd = self.head_dim;
        debug_assert_eq!(kvd, self.k.len() * hd);
        assert!(k.len() >= t * kvd && v.len() >= t * kvd);
        for j in 0..t {
            for h in 0..self.k.len() {
                let o = j * kvd + h * hd;
                self.k[h].extend(k[o..o + hd].iter().map(|&x| f32_to_bf16_bits(x)));
                self.v[h].extend(v[o..o + hd].iter().map(|&x| f32_to_bf16_bits(x)));
            }
        }
    }

    fn truncate(&mut self, len: usize) {
        let n = len * self.head_dim;
        for c in self.k.iter_mut().chain(self.v.iter_mut()) {
            c.truncate(n);
        }
    }

    fn clear(&mut self, shrink: bool) {
        for c in self.k.iter_mut().chain(self.v.iter_mut()) {
            c.clear();
            if shrink {
                c.shrink_to_fit();
            }
        }
    }

    fn bytes(&self) -> usize {
        self.k
            .iter()
            .chain(self.v.iter())
            .map(|c| c.capacity() * 2)
            .sum()
    }
}

/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_dot_f32_avx2(q: &[f32], k: &[u16]) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let n = q.len().min(k.len());
        let (qp, kp) = (q.as_ptr(), k.as_ptr());
        let load_bf16 = |p: *const u16| -> __m256 {
            _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i)),
                16,
            ))
        };
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), load_bf16(kp.add(i)), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i + 8)), load_bf16(kp.add(i + 8)), a1);
            i += 16;
        }
        if i + 8 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), load_bf16(kp.add(i)), a0);
            i += 8;
        }
        let acc = _mm256_add_ps(a0, a1);
        let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        let mut r = _mm_cvtss_f32(s);
        while i < n {
            r += *qp.add(i) * bf16_bits_to_f32(*kp.add(i));
            i += 1;
        }
        r
    }
}

/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_scale_axpy_avx2(o: &mut [f32], corr: f32, w: f32, v: &[u16]) {
    unsafe {
        use std::arch::x86_64::*;
        let n = o.len().min(v.len());
        let (op, vp) = (o.as_mut_ptr(), v.as_ptr());
        let (cv, wv) = (_mm256_set1_ps(corr), _mm256_set1_ps(w));
        let mut i = 0usize;
        while i + 8 <= n {
            let vf = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(vp.add(i) as *const __m128i)),
                16,
            ));
            let ov = _mm256_mul_ps(_mm256_loadu_ps(op.add(i)), cv);
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(wv, vf, ov));
            i += 8;
        }
        while i < n {
            *op.add(i) = *op.add(i) * corr + w * bf16_bits_to_f32(*vp.add(i));
            i += 1;
        }
    }
}

/// AVX2 vectorized `q8_eo` activation packer (round-to-nearest-even, de-interleaved into 32 even + 32 odd i8).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support and `x.len() >= n_groups * 64`,
/// `q8_eo.len() >= n_groups * 64`, `q8_scales.len() >= n_groups`, `q8_bias.len() >= n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_q8_eo_avx2(
    x: &[f32],
    n_groups: usize,
    q8_eo: &mut [i8],
    q8_scales: &mut [f32],
    q8_bias: &mut [f32],
) {
    debug_assert!(x.len() >= n_groups * Q4_GROUP_SIZE);
    debug_assert!(q8_eo.len() >= n_groups * Q4_GROUP_SIZE);
    debug_assert!(q8_scales.len() >= n_groups && q8_bias.len() >= n_groups);
    unsafe {
        use std::arch::x86_64::*;
        let sign_mask = _mm256_set1_ps(-0.0);
        let pos127 = _mm256_set1_epi32(127);
        let neg127 = _mm256_set1_epi32(-127);
        let xp = x.as_ptr();
        let dp = q8_eo.as_mut_ptr();

        for g in 0..n_groups {
            let base = g * Q4_GROUP_SIZE;
            let gp = xp.add(base);
            let mut v = [_mm256_setzero_ps(); 8];
            let mut max_v = _mm256_setzero_ps();
            for (k, slot) in v.iter_mut().enumerate() {
                let vk = _mm256_loadu_ps(gp.add(k * 8));
                *slot = vk;
                let av = _mm256_andnot_ps(sign_mask, vk);
                // Put `av` first so NaN lanes preserve `max_v`.
                max_v = _mm256_max_ps(av, max_v);
            }
            let hi128 = _mm256_extractf128_ps(max_v, 1);
            let m4 = _mm_max_ps(_mm256_castps256_ps128(max_v), hi128);
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
            let max_abs = _mm_cvtss_f32(m1);

            if !max_abs.is_finite()
                || !(Q8_MIN_NORMAL_GROUP..=Q8_MAX_FINITE_GROUP).contains(&max_abs)
            {
                let out_p = dp.add(base);
                let z = _mm256_setzero_si256();
                _mm256_storeu_si256(out_p as *mut __m256i, z);
                _mm256_storeu_si256(out_p.add(32) as *mut __m256i, z);
                *q8_scales.get_unchecked_mut(g) = 0.0;
                *q8_bias.get_unchecked_mut(g) = 0.0;
                continue;
            }

            let scale = max_abs * (1.0 / 127.0);
            let inv_scale = 127.0 / max_abs;
            let v_inv = _mm256_set1_ps(inv_scale);

            let mut ev_i32 = [_mm256_setzero_si256(); 4];
            let mut od_i32 = [_mm256_setzero_si256(); 4];
            let mut sum_v = _mm256_setzero_si256();

            for k in 0..4 {
                let a = v[k * 2];
                let b = v[k * 2 + 1];
                let e = _mm256_permute4x64_epi64(
                    _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88)),
                    0xD8,
                );
                let o = _mm256_permute4x64_epi64(
                    _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD)),
                    0xD8,
                );
                let se = _mm256_mul_ps(_mm256_castsi256_ps(e), v_inv);
                let so = _mm256_mul_ps(_mm256_castsi256_ps(o), v_inv);
                // Zero NaN lanes before cvtps_epi32 so they never map to i32::MIN -> -127.
                let se_clean = _mm256_and_ps(se, _mm256_cmp_ps(se, se, _CMP_ORD_Q));
                let so_clean = _mm256_and_ps(so, _mm256_cmp_ps(so, so, _CMP_ORD_Q));
                let ie = _mm256_max_epi32(
                    neg127,
                    _mm256_min_epi32(pos127, _mm256_cvtps_epi32(se_clean)),
                );
                let io = _mm256_max_epi32(
                    neg127,
                    _mm256_min_epi32(pos127, _mm256_cvtps_epi32(so_clean)),
                );
                ev_i32[k] = ie;
                od_i32[k] = io;
                sum_v = _mm256_add_epi32(sum_v, _mm256_add_epi32(ie, io));
            }

            let e01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(ev_i32[0], ev_i32[1]), 0xD8);
            let e23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(ev_i32[2], ev_i32[3]), 0xD8);
            let e_bytes = _mm256_permute4x64_epi64(_mm256_packs_epi16(e01, e23), 0xD8);

            let o01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(od_i32[0], od_i32[1]), 0xD8);
            let o23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(od_i32[2], od_i32[3]), 0xD8);
            let o_bytes = _mm256_permute4x64_epi64(_mm256_packs_epi16(o01, o23), 0xD8);

            let out_p = dp.add(base);
            _mm256_storeu_si256(out_p as *mut __m256i, e_bytes);
            _mm256_storeu_si256(out_p.add(32) as *mut __m256i, o_bytes);

            let s128 = _mm_add_epi32(
                _mm256_castsi256_si128(sum_v),
                _mm256_extracti128_si256(sum_v, 1),
            );
            let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
            let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
            let sum_q = _mm_cvtsi128_si32(s32);

            *q8_scales.get_unchecked_mut(g) = scale;
            *q8_bias.get_unchecked_mut(g) = -8.0 * (sum_q as f32) * scale;
        }
    }
}

/// Horizontal sum of 8 `f32` lanes in an AVX2 register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn hsum_avx2_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let s4 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

/// 1-row AVX2 integer `Q4_G64` × `q8_eo` dot product (`vpmaddubsw` + `vpmaddwd`).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support and slice lengths matching `scales.len()` groups of 64.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_g64_avx2_q8(
    packed: &[u8],
    scales: &[f32],
    q8_eo: &[i8],
    q8_scales: &[f32],
    q8_bias: &[f32],
) -> f32 {
    debug_assert!(packed.len() >= scales.len() * 32);
    debug_assert!(q8_eo.len() >= scales.len() * Q4_GROUP_SIZE);
    debug_assert!(q8_scales.len() >= scales.len() && q8_bias.len() >= scales.len());
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let mut bias_acc = 0.0f32;
        let p = packed.as_ptr();
        let x = q8_eo.as_ptr();
        for g in 0..scales.len() {
            let p256 = _mm256_loadu_si256(p.add(g * 32) as *const __m256i);
            let lo = _mm256_and_si256(p256, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(p256, 4), mask0f);
            let xp = x.add(g * 64);
            let xe = _mm256_loadu_si256(xp as *const __m256i);
            let xo = _mm256_loadu_si256(xp.add(32) as *const __m256i);
            let pe = _mm256_maddubs_epi16(lo, xe);
            let po = _mm256_maddubs_epi16(hi, xo);
            let d32 = _mm256_madd_epi16(_mm256_add_epi16(pe, po), ones16);
            let sw = *scales.get_unchecked(g);
            let xs = *q8_scales.get_unchecked(g);
            let xb = *q8_bias.get_unchecked(g);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(sw * xs), acc);
            bias_acc += sw * xb;
        }
        hsum_avx2_ps(acc) + bias_acc
    }
}

/// Processes 4 output rows simultaneously in AVX2 integer `Q4_G64` × `q8_eo` so `xe`/`xo`
/// are loaded from L1 once per 4 rows (16-YMM register budget, zero spills).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `r0 + 3 < m.out_dim`, and `x` prepared with `q8_eo`
/// buffers for `m.in_dim`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_g64_avx2_4rows(
    m: &Q4Matrix,
    r0: usize,
    x: PreparedInputRef<'_>,
    out4: &mut [f32; 4],
) {
    debug_assert!(r0 + 3 < m.out_dim);
    debug_assert!(x.q8_eo.len() >= m.in_dim);
    debug_assert!(x.q8_scales.len() >= m.in_dim / Q4_GROUP_SIZE);
    debug_assert!(x.q8_bias.len() >= m.in_dim / Q4_GROUP_SIZE);
    unsafe {
        use std::arch::x86_64::*;
        let ppr = m.in_dim / 2;
        let gpr = m.in_dim / Q4_GROUP_SIZE;
        let mask0f = _mm256_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);

        let p0 = m.packed.as_ptr().add(r0 * ppr);
        let p1 = p0.add(ppr);
        let p2 = p1.add(ppr);
        let p3 = p2.add(ppr);
        let s0 = m.scales.as_ptr().add(r0 * gpr);
        let s1 = s0.add(gpr);
        let s2 = s1.add(gpr);
        let s3 = s2.add(gpr);
        let xp = x.q8_eo.as_ptr();

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;

        for g in 0..gpr {
            let xgp = xp.add(g * 64);
            let xe = _mm256_loadu_si256(xgp as *const __m256i);
            let xo = _mm256_loadu_si256(xgp.add(32) as *const __m256i);
            let xs = *x.q8_scales.get_unchecked(g);
            let xb = *x.q8_bias.get_unchecked(g);
            let goff = g * 32;

            macro_rules! step_row {
                ($pp:expr, $sp:expr, $acc:expr, $bacc:expr) => {{
                    let pv = _mm256_loadu_si256($pp.add(goff) as *const __m256i);
                    let lo = _mm256_and_si256(pv, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                    let pe = _mm256_maddubs_epi16(lo, xe);
                    let po = _mm256_maddubs_epi16(hi, xo);
                    let d32 = _mm256_madd_epi16(_mm256_add_epi16(pe, po), ones16);
                    let sw = *$sp.add(g);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(sw * xs), $acc);
                    $bacc += sw * xb;
                }};
            }
            step_row!(p0, s0, a0, b0);
            step_row!(p1, s1, a1, b1);
            step_row!(p2, s2, a2, b2);
            step_row!(p3, s3, a3, b3);
        }

        out4[0] = hsum_avx2_ps(a0) + b0;
        out4[1] = hsum_avx2_ps(a1) + b1;
        out4[2] = hsum_avx2_ps(a2) + b2;
        out4[3] = hsum_avx2_ps(a3) + b3;
    }
}

/// Processes 2 output rows × 2 tokens simultaneously in AVX2 integer `Q4_G64` × `q8_eo`,
/// unpacking each Q4 weight row once per 2 tokens within a zero-spill 16-YMM register budget
/// (`4` acc + `2` const + `4` act + `2` unpack + `1` bias vec = `13` live vector regs).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`,
/// `r0 + 1 < m.out_dim`, `m.packed.len() >= (r0 + 2) * (m.in_dim / 2)`,
/// `m.scales.len() >= (r0 + 2) * (m.in_dim / Q4_GROUP_SIZE)`, and `x0`/`x1` prepared with
/// `q8_eo.len() >= m.in_dim`, `q8_scales.len() >= gpr`, `q8_bias.len() >= gpr`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_g64_avx2_2x2(
    m: &Q4Matrix,
    r0: usize,
    x0: PreparedInputRef<'_>,
    x1: PreparedInputRef<'_>,
    out: &mut [[f32; 2]; 2],
) {
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    let ppr = m.in_dim / 2;
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE));
    debug_assert!(r0 + 1 < m.out_dim);
    debug_assert!(m.packed.len() >= (r0 + 2) * ppr && m.scales.len() >= (r0 + 2) * gpr);
    debug_assert!(x0.q8_eo.len() >= m.in_dim && x1.q8_eo.len() >= m.in_dim);
    debug_assert!(x0.q8_scales.len() >= gpr && x1.q8_scales.len() >= gpr);
    debug_assert!(x0.q8_bias.len() >= gpr && x1.q8_bias.len() >= gpr);
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);

        let p0 = m.packed.as_ptr().add(r0 * ppr);
        let p1 = p0.add(ppr);
        let s0 = m.scales.as_ptr().add(r0 * gpr);
        let s1 = s0.add(gpr);
        let xp0 = x0.q8_eo.as_ptr();
        let xp1 = x1.q8_eo.as_ptr();

        let mut a00 = _mm256_setzero_ps();
        let mut a01 = _mm256_setzero_ps();
        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();
        let mut b_vec = _mm_setzero_ps(); // [b00, b01, b10, b11]

        for g in 0..gpr {
            let xgp0 = xp0.add(g * 64);
            let xgp1 = xp1.add(g * 64);
            let xe0 = _mm256_loadu_si256(xgp0 as *const __m256i);
            let xo0 = _mm256_loadu_si256(xgp0.add(32) as *const __m256i);
            let xe1 = _mm256_loadu_si256(xgp1 as *const __m256i);
            let xo1 = _mm256_loadu_si256(xgp1.add(32) as *const __m256i);
            let xs0 = *x0.q8_scales.get_unchecked(g);
            let xs1 = *x1.q8_scales.get_unchecked(g);
            let xb0 = *x0.q8_bias.get_unchecked(g);
            let xb1 = *x1.q8_bias.get_unchecked(g);
            let goff = g * 32;
            let sw0 = *s0.add(g);
            let sw1 = *s1.add(g);

            macro_rules! step_row {
                ($pp:expr, $sw:expr, $acc0:expr, $acc1:expr) => {{
                    let pv = _mm256_loadu_si256($pp.add(goff) as *const __m256i);
                    let lo = _mm256_and_si256(pv, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                    let d0 = _mm256_madd_epi16(
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(lo, xe0),
                            _mm256_maddubs_epi16(hi, xo0),
                        ),
                        ones16,
                    );
                    let d1 = _mm256_madd_epi16(
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(lo, xe1),
                            _mm256_maddubs_epi16(hi, xo1),
                        ),
                        ones16,
                    );
                    $acc0 =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps($sw * xs0), $acc0);
                    $acc1 =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps($sw * xs1), $acc1);
                }};
            }
            step_row!(p0, sw0, a00, a01);
            step_row!(p1, sw1, a10, a11);
            b_vec = _mm_fmadd_ps(
                _mm_set_ps(sw1, sw1, sw0, sw0),
                _mm_set_ps(xb1, xb0, xb1, xb0),
                b_vec,
            );
        }

        let mut b = [0.0f32; 4];
        _mm_storeu_ps(b.as_mut_ptr(), b_vec);
        out[0][0] = hsum_avx2_ps(a00) + b[0];
        out[0][1] = hsum_avx2_ps(a01) + b[1];
        out[1][0] = hsum_avx2_ps(a10) + b[2];
        out[1][1] = hsum_avx2_ps(a11) + b[3];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4_g64_vnni(
    packed: &[u8],
    scales: &[f32],
    q8_eo: &[i8],
    q8_scales: &[f32],
    q8_bias: &[f32],
) -> f32 {
    // SAFETY: Caller guarantees AVX-512 VNNI support and slice lengths matching `scales.len()` groups of 64 elements.
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();
        let mut acc = _mm512_setzero_ps();
        let mut bias_acc = 0.0f32;
        let p = packed.as_ptr();
        let x = q8_eo.as_ptr();
        for g in 0..scales.len() {
            let p256 = _mm256_loadu_si256(p.add(g * 32) as *const __m256i);
            let lo = _mm256_and_si256(p256, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(p256, 4), mask0f);
            let w64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            let x64 = _mm512_loadu_si512(x.add(g * 64) as *const __m512i);
            let dot16 = _mm512_dpbusd_epi32(zero, w64, x64);
            let sw = *scales.get_unchecked(g);
            let xs = *q8_scales.get_unchecked(g);
            let xb = *q8_bias.get_unchecked(g);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot16), _mm512_set1_ps(sw * xs), acc);
            bias_acc += sw * xb;
        }
        _mm512_reduce_add_ps(acc) + bias_acc
    }
}

/// Processes 4 output rows simultaneously in AVX-512 VNNI so `x64` is loaded once per 4 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4_g64_vnni_4rows(
    m: &Q4Matrix,
    r0: usize,
    x: PreparedInputRef<'_>,
    out4: &mut [f32; 4],
) {
    // SAFETY: Caller guarantees AVX-512 VNNI support, `r0 + 3 < m.out_dim`, and `x` prepared for `m.in_dim`.
    unsafe {
        use std::arch::x86_64::*;
        let ppr = m.in_dim / 2;
        let gpr = m.in_dim / Q4_GROUP_SIZE;
        let mask0f = _mm256_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();

        let p0 = m.packed.as_ptr().add(r0 * ppr);
        let p1 = p0.add(ppr);
        let p2 = p1.add(ppr);
        let p3 = p2.add(ppr);
        let s0 = m.scales.as_ptr().add(r0 * gpr);
        let s1 = s0.add(gpr);
        let s2 = s1.add(gpr);
        let s3 = s2.add(gpr);
        let xp = x.q8_eo.as_ptr();

        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;

        for g in 0..gpr {
            let x64 = _mm512_loadu_si512(xp.add(g * 64) as *const __m512i);
            let xs = *x.q8_scales.get_unchecked(g);
            let xb = *x.q8_bias.get_unchecked(g);
            let goff = g * 32;

            macro_rules! step_row {
                ($pp:expr, $sp:expr, $acc:expr, $bacc:expr) => {{
                    let pv = _mm256_loadu_si256($pp.add(goff) as *const __m256i);
                    let lo = _mm256_and_si256(pv, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                    let w64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    let d16 = _mm512_dpbusd_epi32(zero, w64, x64);
                    let sw = *$sp.add(g);
                    $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d16), _mm512_set1_ps(sw * xs), $acc);
                    $bacc += sw * xb;
                }};
            }
            step_row!(p0, s0, a0, b0);
            step_row!(p1, s1, a1, b1);
            step_row!(p2, s2, a2, b2);
            step_row!(p3, s3, a3, b3);
        }

        out4[0] = _mm512_reduce_add_ps(a0) + b0;
        out4[1] = _mm512_reduce_add_ps(a1) + b1;
        out4[2] = _mm512_reduce_add_ps(a2) + b2;
        out4[3] = _mm512_reduce_add_ps(a3) + b3;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_q4_g64_avx512(packed: &[u8], scales: &[f32], even: &[f32], odd: &[f32]) -> f32 {
    // SAFETY: Caller guarantees AVX-512F support and slice lengths matching `scales.len()` groups of 64 elements.
    unsafe {
        use std::arch::x86_64::*;
        debug_assert!(packed.len() >= scales.len() * 32);
        debug_assert!(even.len() >= scales.len() * 32 && odd.len() >= scales.len() * 32);
        let mask = _mm512_set1_epi32(0x0F);
        let eight = _mm512_set1_ps(8.0);
        let mut acc = _mm512_setzero_ps();
        let p = packed.as_ptr();
        let e = even.as_ptr();
        let o = odd.as_ptr();
        for (g, &scale) in scales.iter().enumerate() {
            let mut gacc = _mm512_setzero_ps();
            let base = g * 32;
            for k in 0..2 {
                let off = base + k * 16;
                let bytes = _mm_loadu_si128(p.add(off) as *const __m128i);
                let b32 = _mm512_cvtepu8_epi32(bytes);
                let lo = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(b32, mask)), eight);
                let hi = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(b32, 4)), eight);
                gacc = _mm512_fmadd_ps(lo, _mm512_loadu_ps(e.add(off)), gacc);
                gacc = _mm512_fmadd_ps(hi, _mm512_loadu_ps(o.add(off)), gacc);
            }
            acc = _mm512_fmadd_ps(gacc, _mm512_set1_ps(scale), acc);
        }
        _mm512_reduce_add_ps(acc)
    }
}

/// Quantization policy for host-resident CPU inference weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuQuantPolicy {
    Bf16,
    Fixed(QuantTier),
    /// Mixed-precision sensitivity-aware policy using `QuantTier::for_tensor`.
    Auto(QuantTier),
}

impl CpuQuantPolicy {
    pub fn parse(s: &str) -> Option<Self> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "bf16" | "f16" | "fp16" | "none" => Some(Self::Bf16),
            "auto" => Some(Self::Auto(QuantTier::Q4G64)),
            other => QuantTier::parse(other).map(Self::Fixed),
        }
    }

    pub fn resolve_tensor(self, name: &str, total_layers: usize) -> Option<QuantTier> {
        match self {
            Self::Bf16 => None,
            Self::Fixed(tier) => Some(tier),
            Self::Auto(bulk) => Some(QuantTier::for_tensor(name, bulk, total_layers)),
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::Bf16 => "BF16".to_string(),
            Self::Fixed(tier) => tier.as_str().to_string(),
            Self::Auto(bulk) => format!("auto ({} bulk + protected Q6/Q8)", bulk.as_str()),
        }
    }
}

/// Host-resident weight matrix `[out_dim, in_dim]`.
pub enum HostWeight {
    Bf16 {
        data: Vec<u8>,
        out_dim: usize,
        in_dim: usize,
    },
    Q4(Q4Matrix),
    Ladder(LadderMatrix),
}

impl HostWeight {
    /// Builds a host weight from raw BF16 bytes, quantizing to `Q4_G64` when requested and possible.
    pub fn from_bf16(raw: &[u8], out_dim: usize, in_dim: usize, use_q4: bool) -> Self {
        let tier = if use_q4 { Some(QuantTier::Q4G64) } else { None };
        Self::from_bf16_with_tier(raw, out_dim, in_dim, tier)
    }

    /// Builds a host weight using an explicit `.oktin` ladder tier (or BF16 when `None`).
    /// Keeps `Q4_G64` on `Q4Matrix` so AVX-512 VNNI / AVX2 / NEON fast paths stay untouched.
    pub fn from_bf16_with_tier(
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
        tier: Option<QuantTier>,
    ) -> Self {
        match tier {
            Some(QuantTier::Q4G64) if in_dim.is_multiple_of(Q4_GROUP_SIZE) => {
                if let Some(m) = Q4Matrix::from_bf16_bytes(raw, out_dim, in_dim) {
                    return Self::Q4(m);
                }
            }
            Some(t) if in_dim.is_multiple_of(Q4_GROUP_SIZE) => {
                if let Some(m) = LadderMatrix::from_bf16_bytes(t, raw, out_dim, in_dim) {
                    return Self::Ladder(m);
                }
            }
            _ => {}
        }
        Self::Bf16 {
            data: raw[..out_dim * in_dim * 2].to_vec(),
            out_dim,
            in_dim,
        }
    }

    #[inline]
    pub fn needs_q4_prep(&self) -> bool {
        matches!(self, Self::Q4(_))
    }

    pub fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. } => *out_dim,
            Self::Q4(m) => m.out_dim,
            Self::Ladder(m) => m.out_dim,
        }
    }

    pub fn in_dim(&self) -> usize {
        match self {
            Self::Bf16 { in_dim, .. } => *in_dim,
            Self::Q4(m) => m.in_dim,
            Self::Ladder(m) => m.in_dim,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 { data, .. } => data.len(),
            Self::Q4(m) => m.memory_bytes(),
            Self::Ladder(m) => m.memory_bytes(),
        }
    }

    #[inline]
    fn dot_row(&self, r: usize, x: PreparedInputRef<'_>) -> f32 {
        match self {
            Self::Q4(m) => {
                let ppr = m.in_dim / 2;
                let gpr = m.in_dim / Q4_GROUP_SIZE;
                let packed = &m.packed[r * ppr..(r + 1) * ppr];
                let scales = &m.scales[r * gpr..(r + 1) * gpr];
                #[cfg(target_arch = "x86_64")]
                if x.x.len() >= m.in_dim {
                    if has_avx512_vnni()
                        && x.q8_eo.len() >= m.in_dim
                        && x.q8_scales.len() >= gpr
                        && x.q8_bias.len() >= gpr
                    {
                        // SAFETY: AVX-512 VNNI availability and slice lengths verified.
                        return unsafe {
                            dot_q4_g64_vnni(packed, scales, x.q8_eo, x.q8_scales, x.q8_bias)
                        };
                    }
                    if has_avx2_fma()
                        && x.q8_eo.len() >= m.in_dim
                        && x.q8_scales.len() >= gpr
                        && x.q8_bias.len() >= gpr
                    {
                        // SAFETY: AVX2+FMA availability (also covers non-VNNI AVX-512F+AVX2+FMA) and slice lengths verified.
                        return unsafe {
                            dot_q4_g64_avx2_q8(packed, scales, x.q8_eo, x.q8_scales, x.q8_bias)
                        };
                    }
                    if has_avx512f() && x.even.len() >= ppr && x.odd.len() >= ppr {
                        // SAFETY: AVX-512F availability (without AVX2+FMA) and slice lengths verified.
                        return unsafe { dot_q4_g64_avx512(packed, scales, x.even, x.odd) };
                    }
                }
                #[cfg(target_arch = "aarch64")]
                if x.x.len() >= m.in_dim {
                    if has_aarch64_dotprod()
                        && x.q8_eo.len() >= gpr * Q4_GROUP_SIZE
                        && x.q8_scales.len() >= gpr
                    {
                        // SAFETY: ARM64 dotprod availability and slice lengths verified.
                        return unsafe {
                            dot_q4_g64_aarch64_dotprod(packed, scales, x.q8_eo, x.q8_scales)
                        };
                    }
                    if has_aarch64_neon() && x.even.len() >= ppr && x.odd.len() >= ppr {
                        // SAFETY: ARM64 NEON availability and slice lengths verified.
                        return unsafe { dot_q4_g64_aarch64_neon(packed, scales, x.even, x.odd) };
                    }
                }
                dot_q4_g64_row(packed, scales, x.x)
            }
            Self::Ladder(m) => m.dot_row(r, x.x),
            Self::Bf16 { data, in_dim, .. } => {
                crate::dot_bf16_row(&data[r * in_dim * 2..(r + 1) * in_dim * 2], x.x)
            }
        }
    }

    #[inline]
    fn dot_chunk_1(&self, r0: usize, x: PreparedInputRef<'_>, chunk: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if let Self::Q4(m) = self {
            let gpr = m.in_dim / Q4_GROUP_SIZE;
            let ppr = m.in_dim / 2;
            let has_q8 =
                x.q8_eo.len() >= m.in_dim && x.q8_scales.len() >= gpr && x.q8_bias.len() >= gpr;
            let n = chunk.len();
            if has_q8 && has_avx512_vnni() {
                let mut i = 0usize;
                while i + 4 <= n && r0 + i + 3 < m.out_dim {
                    let mut tmp = [0.0f32; 4];
                    // SAFETY: AVX-512 VNNI verified; `r0 + i + 3 < m.out_dim`.
                    unsafe { dot_q4_g64_vnni_4rows(m, r0 + i, x, &mut tmp) };
                    chunk[i..i + 4].copy_from_slice(&tmp);
                    i += 4;
                }
                while i < n {
                    let r = r0 + i;
                    // SAFETY: AVX-512 VNNI and slice lengths verified.
                    chunk[i] = unsafe {
                        dot_q4_g64_vnni(
                            &m.packed[r * ppr..(r + 1) * ppr],
                            &m.scales[r * gpr..(r + 1) * gpr],
                            x.q8_eo,
                            x.q8_scales,
                            x.q8_bias,
                        )
                    };
                    i += 1;
                }
                return;
            }
            if has_q8 && has_avx2_fma() {
                let mut i = 0usize;
                while i + 4 <= n && r0 + i + 3 < m.out_dim {
                    let mut tmp = [0.0f32; 4];
                    // SAFETY: AVX2+FMA verified (also covers non-VNNI AVX-512F+AVX2+FMA); `r0 + i + 3 < m.out_dim`.
                    unsafe { dot_q4_g64_avx2_4rows(m, r0 + i, x, &mut tmp) };
                    chunk[i..i + 4].copy_from_slice(&tmp);
                    i += 4;
                }
                while i < n {
                    let r = r0 + i;
                    // SAFETY: AVX2+FMA and slice lengths verified.
                    chunk[i] = unsafe {
                        dot_q4_g64_avx2_q8(
                            &m.packed[r * ppr..(r + 1) * ppr],
                            &m.scales[r * gpr..(r + 1) * gpr],
                            x.q8_eo,
                            x.q8_scales,
                            x.q8_bias,
                        )
                    };
                    i += 1;
                }
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if let Self::Bf16 { data, in_dim, .. } = self {
            let mut i = 0usize;
            let n = chunk.len();
            while i + 4 <= n {
                let mut tmp = [0.0f32; 4];
                crate::dot_bf16_4rows(data, r0 + i, *in_dim, x.x, &mut tmp);
                chunk[i..i + 4].copy_from_slice(&tmp);
                i += 4;
            }
            while i < n {
                chunk[i] = self.dot_row(r0 + i, x);
                i += 1;
            }
            return;
        }
        for (i, dst) in chunk.iter_mut().enumerate() {
            *dst = self.dot_row(r0 + i, x);
        }
    }

    /// Dequantizes one row into a caller-provided buffer (zero allocation on steady-state decode).
    pub fn row_f32_into(&self, r: usize, out: &mut Vec<f32>) {
        out.clear();
        match self {
            Self::Q4(m) => {
                let ppr = m.in_dim / 2;
                let gpr = m.in_dim / Q4_GROUP_SIZE;
                let packed = &m.packed[r * ppr..(r + 1) * ppr];
                let scales = &m.scales[r * gpr..(r + 1) * gpr];
                out.reserve(m.in_dim);
                for (g, &s) in scales.iter().enumerate() {
                    for &b in &packed[g * 32..(g + 1) * 32] {
                        out.push(((b & 0x0F) as i32 - 8) as f32 * s);
                        out.push((((b >> 4) & 0x0F) as i32 - 8) as f32 * s);
                    }
                }
            }
            Self::Ladder(m) => {
                out.resize(m.in_dim, 0.0);
                m.dequant_row(r, out);
            }
            Self::Bf16 { data, in_dim, .. } => {
                out.reserve(*in_dim);
                for c in data[r * in_dim * 2..(r + 1) * in_dim * 2]
                    .as_chunks::<2>()
                    .0
                {
                    out.push(f32::from_bits(
                        (u16::from_le_bytes([c[0], c[1]]) as u32) << 16,
                    ));
                }
            }
        }
    }

    /// Dequantizes one row (used for embedding lookups).
    pub fn row_f32(&self, r: usize) -> Vec<f32> {
        let mut out = Vec::new();
        self.row_f32_into(r, &mut out);
        out
    }

    /// Zero-allocation single-token matvec: `out[r] = W[r] · x`.
    pub fn matmul_single(&self, x: PreparedInputRef<'_>, out: &mut [f32]) {
        let od = self.out_dim();
        assert_eq!(out.len(), od);
        let rows_per_task = aligned_rows_per_task(od, cpu_threads());
        run_in_cpu_pool(|| {
            out.par_chunks_mut(rows_per_task)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let r0 = ci * rows_per_task;
                    self.dot_chunk_1(r0, x, chunk);
                });
        });
    }

    /// Computes `out[t * out_dim + r] = W[r] · xs[t]` for every token `t`.
    ///
    /// Each weight row is streamed from RAM once and applied to all tokens while it sits in L1,
    /// which turns the prefill from `T` full weight sweeps into one.
    pub fn matmul(&self, xs: &[PreparedInput], out: &mut [f32]) {
        let t = xs.len();
        if t == 0 {
            return;
        }
        let od = self.out_dim();
        assert_eq!(out.len(), t * od);
        let rows_per_task = aligned_rows_per_task(od, cpu_threads());

        if t == 1 {
            self.matmul_single(xs[0].as_ref(), out);
            return;
        }

        // Row-major-by-row scratch `[out_dim, t]`, then transpose into `[t, out_dim]`.
        let mut tmp = vec![0.0f32; od * t];
        #[cfg(target_arch = "x86_64")]
        let (vnni, avx2) = if let Self::Q4(m) = self {
            let gpr = m.in_dim / Q4_GROUP_SIZE;
            let all_q8 = xs.iter().all(|x| {
                let r = x.as_ref();
                r.q8_eo.len() >= m.in_dim && r.q8_scales.len() >= gpr && r.q8_bias.len() >= gpr
            });
            if all_q8 {
                let v = has_avx512_vnni();
                (v, !v && has_avx2_fma())
            } else {
                (false, false)
            }
        } else {
            (false, false)
        };
        run_in_cpu_pool(|| {
            tmp.par_chunks_mut(rows_per_task * t)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let r0 = ci * rows_per_task;
                    let rows_in_chunk = chunk.len() / t;
                    let mut i = 0usize;
                    #[cfg(target_arch = "x86_64")]
                    if let Self::Q4(m) = self {
                        if vnni {
                            while i + 4 <= rows_in_chunk && r0 + i + 3 < m.out_dim {
                                for (j, x) in xs.iter().enumerate() {
                                    let mut tmp4 = [0.0f32; 4];
                                    // SAFETY: AVX-512 VNNI and `all_q8` verified; `r0 + i + 3 < m.out_dim`.
                                    unsafe {
                                        dot_q4_g64_vnni_4rows(m, r0 + i, x.as_ref(), &mut tmp4)
                                    };
                                    for (k, &v) in tmp4.iter().enumerate() {
                                        chunk[(i + k) * t + j] = v;
                                    }
                                }
                                i += 4;
                            }
                        } else if avx2 {
                            while i + 2 <= rows_in_chunk && r0 + i + 1 < m.out_dim {
                                let mut j = 0usize;
                                while j + 2 <= t {
                                    let mut tmp2x2 = [[0.0f32; 2]; 2];
                                    // SAFETY: AVX2+FMA and `all_q8` verified; `r0 + i + 1 < m.out_dim`, `j + 1 < t`.
                                    unsafe {
                                        dot_q4_g64_avx2_2x2(
                                            m,
                                            r0 + i,
                                            xs[j].as_ref(),
                                            xs[j + 1].as_ref(),
                                            &mut tmp2x2,
                                        )
                                    };
                                    chunk[i * t + j] = tmp2x2[0][0];
                                    chunk[i * t + j + 1] = tmp2x2[0][1];
                                    chunk[(i + 1) * t + j] = tmp2x2[1][0];
                                    chunk[(i + 1) * t + j + 1] = tmp2x2[1][1];
                                    j += 2;
                                }
                                if j < t {
                                    chunk[i * t + j] = self.dot_row(r0 + i, xs[j].as_ref());
                                    chunk[(i + 1) * t + j] =
                                        self.dot_row(r0 + i + 1, xs[j].as_ref());
                                }
                                i += 2;
                            }
                        }
                    }
                    while i < rows_in_chunk {
                        let row_out = &mut chunk[i * t..(i + 1) * t];
                        for (dst, x) in row_out.iter_mut().zip(xs.iter()) {
                            *dst = self.dot_row(r0 + i, x.as_ref());
                        }
                        i += 1;
                    }
                });
        });
        const TILE: usize = 16;
        if od * t >= 32 * 1024 && t >= 4 {
            run_in_cpu_pool(|| {
                out.par_chunks_mut(od).enumerate().for_each(|(j, out_row)| {
                    let mut r = 0usize;
                    while r + TILE <= od {
                        for dr in 0..TILE {
                            out_row[r + dr] = tmp[(r + dr) * t + j];
                        }
                        r += TILE;
                    }
                    for (dr, slot) in out_row[r..od].iter_mut().enumerate() {
                        *slot = tmp[(r + dr) * t + j];
                    }
                });
            });
        } else {
            let mut r0 = 0usize;
            while r0 < od {
                let r_end = (r0 + TILE).min(od);
                let mut j0 = 0usize;
                while j0 < t {
                    let j_end = (j0 + TILE).min(t);
                    for r in r0..r_end {
                        for j in j0..j_end {
                            out[j * od + r] = tmp[r * t + j];
                        }
                    }
                    j0 = j_end;
                }
                r0 = r_end;
            }
        }
    }
}

#[inline]
pub(crate) fn gelu_tanh(g: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * g * (1.0 + (SQRT_2_OVER_PI * (g + 0.044_715 * g * g * g)).tanh())
}

#[inline]
pub(crate) fn softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}

/// Model dimensions shared by every CPU layer.
#[derive(Debug, Clone)]
pub struct CpuModelConfig {
    pub hidden: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub inter_dim: usize,
    pub vocab: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub max_seq: usize,
    pub rmsnorm_unit_offset: bool,
    pub scale_embeddings: bool,
    pub use_gelu_tanh: bool,
    pub query_pre_attn_scalar: Option<f32>,
    pub attn_logit_softcapping: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
    pub is_moe: bool,
}

impl CpuModelConfig {
    /// Derives the model dimensions from SafeTensors / `.oktin` metadata and tensor shapes.
    /// Supports unfused Llama/Qwen2/Qwen3, fused Phi-3/4 (`qkv_proj`/`gate_up_proj`),
    /// Gemma 2/3, and sparse MoE (Mixtral / Qwen2-MoE / Qwen3-MoE).
    pub fn from_loader(loader: &dyn ModelFormatLoader, max_seq: usize) -> Result<Self, String> {
        let meta = loader.metadata();
        let entries = loader.tensor_entries();
        let layer_prefix = if entries.iter().any(|e| e.name.starts_with("model.layers.")) {
            "model.layers."
        } else {
            "layers."
        };
        let arch_desc =
            oktin_loader::arch::ModelArch::from_model_type(&meta.model_type).descriptor();
        let shape0_opt = |name: &str| -> Option<usize> {
            entries
                .iter()
                .find(|e| e.name == name)
                .and_then(|e| e.shape.first().copied())
        };
        let hidden = meta.hidden_size as usize;
        let num_heads_raw = meta.num_attention_heads as usize;
        let num_kv_heads_raw = meta.num_key_value_heads as usize;
        let (q_dim, kv_dim, num_heads, num_kv_heads, head_dim) = if let (Some(qd), Some(kvd)) = (
            shape0_opt(&format!("{layer_prefix}0.self_attn.q_proj.weight")),
            shape0_opt(&format!("{layer_prefix}0.self_attn.k_proj.weight")),
        ) {
            let nh = if num_heads_raw > 0 {
                num_heads_raw
            } else {
                (qd / 128).max(1)
            };
            let hd = meta.head_dim.unwrap_or((qd / nh).max(1));
            if hd == 0 {
                return Err("invalid model config: head_dim must be > 0".to_string());
            }
            let nkv = if num_kv_heads_raw > 0 {
                num_kv_heads_raw
            } else {
                (kvd / hd).max(1)
            };
            if qd != nh * hd {
                return Err(format!(
                    "q_proj row mismatch: got {qd}, expected {} ({nh}*{hd})",
                    nh * hd
                ));
            }
            if kvd != nkv * hd {
                return Err(format!(
                    "k_proj row mismatch: got {kvd}, expected {} ({nkv}*{hd})",
                    nkv * hd
                ));
            }
            (qd, kvd, nh, nkv, hd)
        } else if let Some(qkv_rows) =
            shape0_opt(&format!("{layer_prefix}0.self_attn.qkv_proj.weight"))
        {
            let nh = if num_heads_raw > 0 {
                num_heads_raw
            } else {
                return Err("missing num_attention_heads for fused qkv_proj".to_string());
            };
            let nkv = if num_kv_heads_raw > 0 {
                num_kv_heads_raw
            } else {
                nh
            };
            let hd = meta.head_dim.unwrap_or_else(|| (hidden / nh).max(1));
            let qd = nh * hd;
            let kvd = nkv * hd;
            if qkv_rows != qd + 2 * kvd {
                return Err(format!(
                    "fused qkv_proj row mismatch: got {qkv_rows}, expected {} ({qd}+2*{kvd})",
                    qd + 2 * kvd
                ));
            }
            (qd, kvd, nh, nkv, hd)
        } else {
            return Err(format!(
                "missing tensor: {layer_prefix}0.self_attn.q_proj.weight (or qkv_proj.weight)"
            ));
        };
        let (inter_dim, is_moe) = if let Some(id) =
            shape0_opt(&format!("{layer_prefix}0.mlp.gate_proj.weight"))
        {
            (id, false)
        } else if let Some(gu) = shape0_opt(&format!("{layer_prefix}0.mlp.gate_up_proj.weight")) {
            if !gu.is_multiple_of(2) {
                return Err(format!("fused gate_up_proj has odd row count: {gu}"));
            }
            (gu / 2, false)
        } else if let Some(id) = shape0_opt(&format!(
            "{layer_prefix}0.block_sparse_moe.experts.0.w1.weight"
        )) {
            (id, true)
        } else if let Some(id) =
            shape0_opt(&format!("{layer_prefix}0.mlp.experts.0.gate_proj.weight"))
        {
            (id, true)
        } else {
            return Err(format!(
                "missing tensor: {layer_prefix}0.mlp.gate_proj.weight (or gate_up_proj / experts)"
            ));
        };
        let use_gelu_tanh = arch_desc.activation == oktin_loader::arch::ActivationKind::GeluTanh
            || meta
                .hidden_act
                .as_deref()
                .is_some_and(|a| a.to_ascii_lowercase().contains("gelu"));
        let prf = meta.partial_rotary_factor;
        let rotary_dim = if prf > 0.0 && prf < 1.0 {
            (((head_dim as f32 * prf) as usize) & !1).clamp(2, head_dim)
        } else {
            head_dim
        };
        Ok(Self {
            hidden,
            q_dim,
            kv_dim,
            inter_dim,
            vocab: meta.vocab_size as usize,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rms_eps: if meta.rms_norm_eps > 0.0 {
                meta.rms_norm_eps
            } else {
                1e-6
            },
            rope_theta: if meta.rope_theta > 0.0 {
                meta.rope_theta
            } else {
                arch_desc.default_rope_theta
            },
            max_seq,
            rmsnorm_unit_offset: arch_desc.rmsnorm_unit_offset,
            scale_embeddings: arch_desc.scale_embeddings,
            use_gelu_tanh,
            query_pre_attn_scalar: meta.query_pre_attn_scalar,
            attn_logit_softcapping: meta.attn_logit_softcapping,
            final_logit_softcapping: meta.final_logit_softcapping,
            is_moe: is_moe || arch_desc.is_moe,
        })
    }
}

/// Pre-computed rotate-half RoPE frequencies (avoids `powf` per element per token).
/// Supports partial rotary embeddings (`rotary_dim < head_dim`, e.g. Phi-4-mini `0.75 * 128 = 96`).
pub struct Rope {
    inv_freq: Vec<f32>,
    head_dim: usize,
    rotary_dim: usize,
}

impl Rope {
    pub fn new(head_dim: usize, theta: f32) -> Self {
        Self::new_partial(head_dim, head_dim, theta)
    }

    pub fn new_partial(head_dim: usize, rotary_dim: usize, theta: f32) -> Self {
        let r_dim = (rotary_dim.min(head_dim) & !1).max(2).min(head_dim);
        let half = r_dim / 2;
        let inv_freq = (0..half)
            .map(|i| 1.0 / theta.powf((2.0 * i as f32) / r_dim as f32))
            .collect();
        Self {
            inv_freq,
            head_dim,
            rotary_dim: r_dim,
        }
    }

    fn apply(&self, heads: &mut [f32], pos: usize) {
        let half = self.rotary_dim / 2;
        if half <= 128 {
            let mut sc = [(0.0f32, 1.0f32); 128];
            for (i, &f) in self.inv_freq.iter().take(half).enumerate() {
                sc[i] = (pos as f32 * f).sin_cos();
            }
            for head in heads.chunks_exact_mut(self.head_dim) {
                for (i, &(s, c)) in sc[..half].iter().enumerate() {
                    let x0 = head[i];
                    let x1 = head[i + half];
                    head[i] = x0 * c - x1 * s;
                    head[i + half] = x1 * c + x0 * s;
                }
            }
            return;
        }
        let sc: Vec<(f32, f32)> = self
            .inv_freq
            .iter()
            .map(|f| (pos as f32 * f).sin_cos())
            .collect();
        for head in heads.chunks_exact_mut(self.head_dim) {
            for (i, &(s, c)) in sc.iter().enumerate() {
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x1 * c + x0 * s;
            }
        }
    }
}

pub(crate) fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    rmsnorm_into(x, w, eps, &mut out);
    out
}

pub(crate) fn rmsnorm_into(x: &[f32], w: &[f32], eps: f32, dst: &mut Vec<f32>) {
    let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x.len().max(1) as f64);
    let inv = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
    dst.clear();
    dst.reserve(x.len());
    for (&a, &b) in x.iter().zip(w) {
        dst.push(a * inv * b);
    }
}

pub(crate) fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x.len().max(1) as f64);
    let inv = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
    for (a, &b) in x.iter_mut().zip(w) {
        *a = *a * inv * b;
    }
}

pub(crate) fn decode_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

/// One sparse MoE expert FFN triplet (`gate`/`w1`, `up`/`w3`, `down`/`w2`).
pub struct CpuMoeExpert {
    pub gate_w: HostWeight,
    pub up_w: HostWeight,
    pub down_w: HostWeight,
}

/// Sparse MoE router + experts block (Mixtral / Qwen2-MoE / Qwen3-MoE).
pub struct CpuMoeBlock {
    pub router: Vec<f32>,
    pub num_experts: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub experts: Vec<CpuMoeExpert>,
}

impl CpuMoeBlock {
    pub fn memory_bytes(&self) -> usize {
        self.router.len() * 4
            + self
                .experts
                .iter()
                .map(|e| e.gate_w.memory_bytes() + e.up_w.memory_bytes() + e.down_w.memory_bytes())
                .sum::<usize>()
    }

    /// Executes sparse top-k MoE routing for one token (`x.len() == hidden`) and returns `[hidden]`.
    pub fn forward_token(&self, x: &[f32], use_gelu_tanh: bool) -> (Vec<f32>, Vec<(usize, f32)>) {
        let mut logits = vec![0.0f32; self.num_experts];
        for (e_idx, logit) in logits.iter_mut().enumerate() {
            let row = &self.router[e_idx * self.hidden..(e_idx + 1) * self.hidden];
            *logit = row.iter().zip(x).map(|(&a, &b)| a * b).sum();
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, (l - max_l).exp()))
            .collect();
        let sum_all: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
        for (_, p) in &mut probs {
            *p /= sum_all;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let k = self.top_k.min(self.num_experts).max(1);
        probs.truncate(k);
        if self.norm_topk_prob {
            let sum_k: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
            for (_, p) in &mut probs {
                *p /= sum_k;
            }
        }
        let mut out = vec![0.0f32; self.hidden];
        let x_prep = PreparedInput::new(x.to_vec());
        for &(expert_id, weight) in &probs {
            let ex = &self.experts[expert_id];
            let id = ex.gate_w.out_dim();
            let mut gate = vec![0.0f32; id];
            let mut up = vec![0.0f32; id];
            ex.gate_w.matmul(std::slice::from_ref(&x_prep), &mut gate);
            ex.up_w.matmul(std::slice::from_ref(&x_prep), &mut up);
            let act_vec: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| {
                    let a = if use_gelu_tanh {
                        gelu_tanh(g)
                    } else {
                        g / (1.0 + (-g).exp())
                    };
                    a * u
                })
                .collect();
            let act_prep = PreparedInput::new_for(act_vec, ex.down_w.needs_q4_prep());
            let mut e_out = vec![0.0f32; self.hidden];
            ex.down_w.matmul(&[act_prep], &mut e_out);
            for (o, &v) in out.iter_mut().zip(&e_out) {
                *o += weight * v;
            }
        }
        (out, probs)
    }
}

/// One transformer decoder layer resident in RAM, with its own KV cache.
pub struct CpuLayer {
    pub in_norm: Vec<f32>,
    pub q_w: HostWeight,
    pub q_b: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_w: HostWeight,
    pub k_b: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub v_w: HostWeight,
    pub v_b: Option<Vec<f32>>,
    pub o_w: HostWeight,
    pub post_norm: Vec<f32>,
    pub pre_ffn_norm: Option<Vec<f32>>,
    pub post_ffn_norm: Option<Vec<f32>>,
    pub gate_w: HostWeight,
    pub up_w: HostWeight,
    pub down_w: HostWeight,
    pub moe: Option<CpuMoeBlock>,
    kv: HeadMajorKv,
}

impl CpuLayer {
    /// Loads layer `l` from the model, quantizing projections to `Q4_G64` when `use_q4` is set.
    /// The mmap pages of every tensor are released right after the copy so RSS stays bounded.
    pub fn load(loader: &dyn ModelFormatLoader, l: usize, use_q4: bool) -> Result<Self, String> {
        Self::load_with_cache(loader, l, use_q4, None, None)
    }

    /// Loads layer `l` with an optional device-agnostic `.oktin` Q4 cache reader/writer.
    /// On a cache hit for `Q4_G64` weights, the BF16 `.safetensors` pages are never even faulted.
    pub fn load_with_cache(
        loader: &dyn ModelFormatLoader,
        l: usize,
        use_q4: bool,
        q4_cache: Option<&oktin_loader::q4_cache::Q4CacheMmap>,
        cache_writer: Option<&mut oktin_loader::q4_cache::Q4CacheWriter>,
    ) -> Result<Self, String> {
        let policy = if use_q4 {
            CpuQuantPolicy::Fixed(QuantTier::Q4G64)
        } else {
            CpuQuantPolicy::Bf16
        };
        Self::load_with_policy_and_cache(
            loader,
            l,
            loader.metadata().layer_count as usize,
            policy,
            q4_cache,
            cache_writer,
        )
    }

    /// Loads layer `l` using a full [`CpuQuantPolicy`] (supports `Q2_I64`–`Q8_G64`, `auto`, `bf16`).
    pub fn load_with_policy(
        loader: &dyn ModelFormatLoader,
        l: usize,
        total_layers: usize,
        policy: CpuQuantPolicy,
    ) -> Result<Self, String> {
        Self::load_with_policy_and_cache(loader, l, total_layers, policy, None, None)
    }

    /// Loads layer `l` with a full [`CpuQuantPolicy`] and optional `.oktin` Q4 cache reader/writer.
    pub fn load_with_policy_and_cache(
        loader: &dyn ModelFormatLoader,
        l: usize,
        total_layers: usize,
        policy: CpuQuantPolicy,
        q4_cache: Option<&oktin_loader::q4_cache::Q4CacheMmap>,
        mut cache_writer: Option<&mut oktin_loader::q4_cache::Q4CacheWriter>,
    ) -> Result<Self, String> {
        let meta = loader.metadata();
        let arch_desc =
            oktin_loader::arch::ModelArch::from_model_type(&meta.model_type).descriptor();
        let unit_offset = arch_desc.rmsnorm_unit_offset;
        let entries = loader.tensor_entries();
        let layer_prefix = if entries.iter().any(|e| e.name.starts_with("model.layers.")) {
            "model.layers."
        } else {
            "layers."
        };
        let layer_base = format!("{layer_prefix}{l}.");
        let read = |name: &str| -> Result<&[u8], String> {
            loader
                .weights_slice(name)
                .map_err(|e| format!("read {name}: {e}"))
        };
        let mut weight = |suffix: &str| -> Result<HostWeight, String> {
            let name = format!("{layer_base}{suffix}");
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let tier = policy.resolve_tensor(&name, total_layers);
            if tier == Some(QuantTier::Q4G64)
                && e.shape.len() == 2
                && let Some(cache) = q4_cache
                && let Some((od, id, q4, scales)) = cache.get(&name)
                && od == e.shape[0]
                && id == e.shape[1]
                && let Some(m) = Q4Matrix::from_raw_bf16_scales(q4, scales, od, id)
            {
                cache.advise_dont_need(&name);
                return Ok(HostWeight::Q4(m));
            }
            let bytes = read(&name)?;
            let bf16 = to_bf16_bytes(&name, e.dtype, bytes)?;
            let (out_dim, in_dim) = match e.shape.as_slice() {
                [o, i] => (*o, *i),
                _ => (1, bf16.len() / 2),
            };
            let w = HostWeight::from_bf16_with_tier(&bf16, out_dim, in_dim, tier);
            if let (Some(writer), HostWeight::Q4(m)) = (cache_writer.as_deref_mut(), &w) {
                let scales_bf16 = m.scales_to_bf16_bytes();
                let _ = writer.write_entry(&oktin_loader::q4_cache::Q4CacheEntry {
                    name: &name,
                    out_dim: m.out_dim,
                    in_dim: m.in_dim,
                    q4_data: &m.packed,
                    scales_bf16: &scales_bf16,
                });
            }
            let _ = loader.advise_tensor(&name, AdviceHint::DontNeed);
            Ok(w)
        };
        let vec_opt = |suffix: &str| -> Result<Option<Vec<f32>>, String> {
            let name = format!("{layer_base}{suffix}");
            if let Some(e) = entries.iter().find(|e| e.name == name) {
                Ok(Some(decode_tensor_to_f32(&name, e.dtype, read(&name)?)?))
            } else {
                Ok(None)
            }
        };
        let norm_opt = |suffix: &str| -> Result<Option<Vec<f32>>, String> {
            let mut v = vec_opt(suffix)?;
            if unit_offset && let Some(ref mut buf) = v {
                for x in buf.iter_mut() {
                    *x += 1.0;
                }
            }
            Ok(v)
        };
        let norm_req = |suffix: &str| -> Result<Vec<f32>, String> {
            norm_opt(suffix)?.ok_or_else(|| format!("missing tensor: {layer_base}{suffix}"))
        };

        // Load Q/K/V (supports both unfused q_proj/k_proj/v_proj and Phi-3/4 fused qkv_proj)
        let (q_w, q_b, k_w, k_b, v_w, v_b) = if entries
            .iter()
            .any(|e| e.name == format!("{layer_base}self_attn.q_proj.weight"))
        {
            (
                weight("self_attn.q_proj.weight")?,
                vec_opt("self_attn.q_proj.bias")?,
                weight("self_attn.k_proj.weight")?,
                vec_opt("self_attn.k_proj.bias")?,
                weight("self_attn.v_proj.weight")?,
                vec_opt("self_attn.v_proj.bias")?,
            )
        } else {
            let name = format!("{layer_base}self_attn.qkv_proj.weight");
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let bf16 = to_bf16_bytes(&name, e.dtype, read(&name)?)?;
            let hidden = meta.hidden_size as usize;
            let nh = meta.num_attention_heads as usize;
            let nkv = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as usize
            } else {
                nh
            };
            let hd = meta.head_dim.unwrap_or_else(|| (hidden / nh.max(1)).max(1));
            let qd = nh * hd;
            let kvd = nkv * hd;
            let row_b = hidden * 2;
            let q_slice = &bf16[0..qd * row_b];
            let k_slice = &bf16[qd * row_b..(qd + kvd) * row_b];
            let v_slice = &bf16[(qd + kvd) * row_b..(qd + 2 * kvd) * row_b];
            let q_t = policy.resolve_tensor(
                &format!("{layer_base}self_attn.q_proj.weight"),
                total_layers,
            );
            let k_t = policy.resolve_tensor(
                &format!("{layer_base}self_attn.k_proj.weight"),
                total_layers,
            );
            let v_t = policy.resolve_tensor(
                &format!("{layer_base}self_attn.v_proj.weight"),
                total_layers,
            );
            let qkv_b = vec_opt("self_attn.qkv_proj.bias")?;
            let (qb, kb, vb) = if let Some(b) = qkv_b {
                (
                    Some(b[0..qd].to_vec()),
                    Some(b[qd..qd + kvd].to_vec()),
                    Some(b[qd + kvd..qd + 2 * kvd].to_vec()),
                )
            } else {
                (None, None, None)
            };
            let _ = loader.advise_tensor(&name, AdviceHint::DontNeed);
            (
                HostWeight::from_bf16_with_tier(q_slice, qd, hidden, q_t),
                qb,
                HostWeight::from_bf16_with_tier(k_slice, kvd, hidden, k_t),
                kb,
                HostWeight::from_bf16_with_tier(v_slice, kvd, hidden, v_t),
                vb,
            )
        };

        // Load MLP: Dense (gate/up/down), Phi-3/4 fused (gate_up_proj), or Sparse MoE (Mixtral/Qwen-MoE)
        let mixtral_router = format!("{layer_base}block_sparse_moe.gate.weight");
        let qwen_router = format!("{layer_base}mlp.gate.weight");
        let (gate_w, up_w, down_w, moe) = if entries
            .iter()
            .any(|e| e.name == format!("{layer_base}mlp.gate_proj.weight"))
        {
            (
                weight("mlp.gate_proj.weight")?,
                weight("mlp.up_proj.weight")?,
                weight("mlp.down_proj.weight")?,
                None,
            )
        } else if entries
            .iter()
            .any(|e| e.name == format!("{layer_base}mlp.gate_up_proj.weight"))
        {
            let name = format!("{layer_base}mlp.gate_up_proj.weight");
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let bf16 = to_bf16_bytes(&name, e.dtype, read(&name)?)?;
            let (total_rows, in_dim) = match e.shape.as_slice() {
                [o, i] => (*o, *i),
                _ => return Err(format!("invalid gate_up_proj shape in {name}")),
            };
            let id = total_rows / 2;
            let mid = id * in_dim * 2;
            let gt =
                policy.resolve_tensor(&format!("{layer_base}mlp.gate_proj.weight"), total_layers);
            let ut =
                policy.resolve_tensor(&format!("{layer_base}mlp.up_proj.weight"), total_layers);
            let _ = loader.advise_tensor(&name, AdviceHint::DontNeed);
            (
                HostWeight::from_bf16_with_tier(&bf16[..mid], id, in_dim, gt),
                HostWeight::from_bf16_with_tier(&bf16[mid..], id, in_dim, ut),
                weight("mlp.down_proj.weight")?,
                None,
            )
        } else if let Some((router_name, is_mixtral)) =
            if entries.iter().any(|e| e.name == mixtral_router) {
                Some((mixtral_router, true))
            } else if entries.iter().any(|e| e.name == qwen_router) {
                Some((qwen_router, false))
            } else {
                None
            }
        {
            let re = entries
                .iter()
                .find(|e| e.name == router_name)
                .ok_or_else(|| format!("missing router: {router_name}"))?;
            let router = decode_tensor_to_f32(&router_name, re.dtype, read(&router_name)?)?;
            let num_experts = re.shape.first().copied().unwrap_or(meta.num_experts);
            let hidden = re
                .shape
                .get(1)
                .copied()
                .unwrap_or(meta.hidden_size as usize);
            let top_k = meta.num_experts_per_tok.max(1);
            let mut experts = Vec::with_capacity(num_experts);
            for ei in 0..num_experts {
                let (g_sfx, u_sfx, d_sfx) = if is_mixtral {
                    (
                        format!("block_sparse_moe.experts.{ei}.w1.weight"),
                        format!("block_sparse_moe.experts.{ei}.w3.weight"),
                        format!("block_sparse_moe.experts.{ei}.w2.weight"),
                    )
                } else {
                    (
                        format!("mlp.experts.{ei}.gate_proj.weight"),
                        format!("mlp.experts.{ei}.up_proj.weight"),
                        format!("mlp.experts.{ei}.down_proj.weight"),
                    )
                };
                experts.push(CpuMoeExpert {
                    gate_w: weight(&g_sfx)?,
                    up_w: weight(&u_sfx)?,
                    down_w: weight(&d_sfx)?,
                });
            }
            let dummy = HostWeight::Bf16 {
                data: Vec::new(),
                out_dim: 0,
                in_dim: 0,
            };
            let dummy2 = HostWeight::Bf16 {
                data: Vec::new(),
                out_dim: 0,
                in_dim: 0,
            };
            let dummy3 = HostWeight::Bf16 {
                data: Vec::new(),
                out_dim: 0,
                in_dim: 0,
            };
            (
                dummy,
                dummy2,
                dummy3,
                Some(CpuMoeBlock {
                    router,
                    num_experts,
                    hidden,
                    top_k,
                    norm_topk_prob: meta.norm_topk_prob,
                    experts,
                }),
            )
        } else {
            return Err(format!("missing MLP tensors in layer {l}"));
        };

        Ok(Self {
            in_norm: norm_req("input_layernorm.weight")?,
            q_w,
            q_b,
            q_norm: norm_opt("self_attn.q_norm.weight")?,
            k_w,
            k_b,
            k_norm: norm_opt("self_attn.k_norm.weight")?,
            v_w,
            v_b,
            o_w: weight("self_attn.o_proj.weight")?,
            post_norm: norm_req("post_attention_layernorm.weight")?,
            pre_ffn_norm: norm_opt("pre_feedforward_layernorm.weight")?,
            post_ffn_norm: norm_opt("post_feedforward_layernorm.weight")?,
            gate_w,
            up_w,
            down_w,
            moe,
            kv: HeadMajorKv::default(),
        })
    }

    pub fn weights_bytes(&self) -> usize {
        [
            &self.q_w,
            &self.k_w,
            &self.v_w,
            &self.o_w,
            &self.gate_w,
            &self.up_w,
            &self.down_w,
        ]
        .iter()
        .map(|w| w.memory_bytes())
        .sum::<usize>()
            + self.moe.as_ref().map_or(0, CpuMoeBlock::memory_bytes)
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.kv.bytes()
    }

    pub fn memory_bytes(&self) -> usize {
        self.weights_bytes() + self.kv_cache_bytes()
    }

    /// Drops cached positions `>= len` (longest-common-prefix KV reuse).
    /// `_kv_dim` is kept for API compatibility; the head width is stored in the cache itself.
    pub fn truncate(&mut self, len: usize, _kv_dim: usize) {
        self.kv.truncate(len);
    }

    /// Clears every head's positions while preserving the head count.
    pub fn clear(&mut self) {
        self.kv.clear(false);
    }

    pub fn clear_and_shrink(&mut self) {
        self.kv.clear(true);
    }

    /// Runs this layer over `hidden = [t, cfg.hidden]` for positions `start_pos..start_pos + t`.
    pub fn forward(
        &mut self,
        hidden: &mut [f32],
        start_pos: usize,
        cfg: &CpuModelConfig,
        rope: &Rope,
    ) {
        let mut scratch = CpuDecodeScratch::default();
        self.forward_with_scratch(hidden, start_pos, cfg, rope, &mut scratch);
    }

    /// Runs this layer reusing caller-provided scratch buffers (zero steady-state allocs).
    pub fn forward_with_scratch(
        &mut self,
        hidden: &mut [f32],
        start_pos: usize,
        cfg: &CpuModelConfig,
        rope: &Rope,
        scratch: &mut CpuDecodeScratch,
    ) {
        let h = cfg.hidden;
        let t = hidden.len() / h;
        let (qd, kvd, hd) = (cfg.q_dim, cfg.kv_dim, cfg.head_dim);

        let need_qkv_prep =
            self.q_w.needs_q4_prep() || self.k_w.needs_q4_prep() || self.v_w.needs_q4_prep();
        let mut q = std::mem::take(&mut scratch.q);
        q.resize(t * qd, 0.0);
        let mut k = std::mem::take(&mut scratch.k);
        k.resize(t * kvd, 0.0);
        let mut v = std::mem::take(&mut scratch.v);
        v.resize(t * kvd, 0.0);
        if t == 1 {
            rmsnorm_into(hidden, &self.in_norm, cfg.rms_eps, &mut scratch.normed_buf);
            let x = scratch.prep.prepare(&scratch.normed_buf, need_qkv_prep);
            let threads = cpu_threads();
            let rpt_q = aligned_rows_per_task(qd, threads);
            let rpt_kv = aligned_rows_per_task(kvd, threads);
            run_in_cpu_pool(|| {
                rayon::join(
                    || {
                        q.par_chunks_mut(rpt_q)
                            .enumerate()
                            .for_each(|(ci, chunk)| self.q_w.dot_chunk_1(ci * rpt_q, x, chunk));
                    },
                    || {
                        rayon::join(
                            || {
                                k.par_chunks_mut(rpt_kv)
                                    .enumerate()
                                    .for_each(|(ci, chunk)| {
                                        self.k_w.dot_chunk_1(ci * rpt_kv, x, chunk);
                                    });
                            },
                            || {
                                v.par_chunks_mut(rpt_kv)
                                    .enumerate()
                                    .for_each(|(ci, chunk)| {
                                        self.v_w.dot_chunk_1(ci * rpt_kv, x, chunk);
                                    });
                            },
                        );
                    },
                );
            });
        } else {
            let normed: Vec<PreparedInput> = hidden
                .chunks_exact(h)
                .map(|x| {
                    PreparedInput::new_for(rmsnorm(x, &self.in_norm, cfg.rms_eps), need_qkv_prep)
                })
                .collect();
            self.q_w.matmul(&normed, &mut q);
            self.k_w.matmul(&normed, &mut k);
            self.v_w.matmul(&normed, &mut v);
        }

        for (buf, bias, dim) in [
            (&mut q, &self.q_b, qd),
            (&mut k, &self.k_b, kvd),
            (&mut v, &self.v_b, kvd),
        ] {
            if let Some(b) = bias {
                for row in buf.chunks_exact_mut(dim) {
                    for (x, bi) in row.iter_mut().zip(b) {
                        *x += bi;
                    }
                }
            }
        }
        // Optional per-head QK-Norm (Qwen3, Gemma 3) applied before RoPE.
        if let Some(ref qn) = self.q_norm
            && qn.len() == hd
        {
            for head_slice in q.chunks_exact_mut(hd) {
                rmsnorm_inplace(head_slice, qn, cfg.rms_eps);
            }
        }
        if let Some(ref kn) = self.k_norm
            && kn.len() == hd
        {
            for head_slice in k.chunks_exact_mut(hd) {
                rmsnorm_inplace(head_slice, kn, cfg.rms_eps);
            }
        }
        for j in 0..t {
            rope.apply(&mut q[j * qd..(j + 1) * qd], start_pos + j);
            rope.apply(&mut k[j * kvd..(j + 1) * kvd], start_pos + j);
        }

        let n_kv = cfg.num_kv_heads.max(1);
        let n_h = cfg.num_heads.max(1);
        // Head-major KV requires K/V rows to be exactly `n_kv` heads of width `hd`.
        assert_eq!(
            kvd,
            n_kv * hd,
            "CPU KV layout requires kv_dim == num_kv_heads * head_dim"
        );
        self.kv.ensure(n_kv, hd, cfg.max_seq);
        self.kv.truncate(start_pos);
        self.kv.append(t, kvd, &k, &v);

        // Causal GQA attention, parallel over (token, head).
        let scale = 1.0 / cfg.query_pre_attn_scalar.unwrap_or(hd as f32).sqrt();
        let attn_softcap = cfg.attn_logit_softcapping.unwrap_or(0.0);
        let mut attn = std::mem::take(&mut scratch.attn);
        attn.resize(t * qd, 0.0);
        attn.fill(0.0);
        let (kc, vc) = (&self.kv.k, &self.kv.v);
        let q_ref = &q;
        let avx2 = avx2_fma_token();
        run_in_cpu_pool(|| {
            attn.par_chunks_mut(hd)
                .enumerate()
                .for_each(|(idx, out_h)| {
                    let j = idx / n_h;
                    let head = idx % n_h;
                    let kv_h = (head * n_kv) / n_h;
                    let seq = start_pos + j + 1;
                    let qh = &q_ref[j * qd + head * hd..j * qd + (head + 1) * hd];
                    // Single-pass online softmax (FlashAttention-style): zero `scores` Vec alloc.
                    attn_head(
                        avx2,
                        qh,
                        &kc[kv_h],
                        &vc[kv_h],
                        hd,
                        seq,
                        scale,
                        attn_softcap,
                        out_h,
                    );
                });
        });

        let need_o_prep = self.o_w.needs_q4_prep();
        let mut proj = std::mem::take(&mut scratch.proj);
        proj.resize(t * h, 0.0);
        if t == 1 {
            let attn_ref = scratch.prep.prepare(&attn, need_o_prep);
            self.o_w.matmul_single(attn_ref, &mut proj);
        } else {
            let attn_in: Vec<PreparedInput> = attn
                .chunks_exact(qd)
                .map(|a| PreparedInput::new_for(a.to_vec(), need_o_prep))
                .collect();
            self.o_w.matmul(&attn_in, &mut proj);
        }
        // Gemma 2/3 sandwich norm: normalize attention output with post_attention_layernorm
        // before adding to residual, then use pre_feedforward_layernorm before MLP.
        if self.pre_ffn_norm.is_some() {
            for row in proj.chunks_exact_mut(h) {
                rmsnorm_inplace(row, &self.post_norm, cfg.rms_eps);
            }
        }
        for (x, p) in hidden.iter_mut().zip(&proj) {
            *x += p;
        }

        let mlp_norm = self.pre_ffn_norm.as_deref().unwrap_or(&self.post_norm);
        if let Some(ref moe_block) = self.moe {
            for row in hidden.chunks_exact_mut(h) {
                let normed_row = rmsnorm(row, mlp_norm, cfg.rms_eps);
                let (e_out, _active) = moe_block.forward_token(&normed_row, cfg.use_gelu_tanh);
                for (x, p) in row.iter_mut().zip(&e_out) {
                    *x += p;
                }
            }
            scratch.q = q;
            scratch.k = k;
            scratch.v = v;
            scratch.attn = attn;
            scratch.proj = proj;
            return;
        }

        let need_ffn_prep = self.gate_w.needs_q4_prep() || self.up_w.needs_q4_prep();
        let need_down_prep = self.down_w.needs_q4_prep();
        let id = cfg.inter_dim;
        let use_gelu = cfg.use_gelu_tanh;
        if t == 1 {
            rmsnorm_into(hidden, mlp_norm, cfg.rms_eps, &mut scratch.normed_buf);
            let x = scratch.prep.prepare(&scratch.normed_buf, need_ffn_prep);
            let rpt = aligned_rows_per_task(id, cpu_threads());
            let mut fused = std::mem::take(&mut scratch.fused);
            fused.resize(id, 0.0);
            run_in_cpu_pool(|| {
                const TILE: usize = 256;
                fused
                    .par_chunks_mut(rpt)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        let r0 = ci * rpt;
                        let mut gbuf = [0.0f32; TILE];
                        for (ti, sub) in chunk.chunks_mut(TILE).enumerate() {
                            let off = r0 + ti * TILE;
                            let len = sub.len();
                            self.gate_w.dot_chunk_1(off, x, &mut gbuf[..len]);
                            self.up_w.dot_chunk_1(off, x, sub);
                            for (u, &g) in sub.iter_mut().zip(&gbuf[..len]) {
                                *u *= if use_gelu {
                                    gelu_tanh(g)
                                } else {
                                    g / (1.0 + (-g).exp())
                                };
                            }
                        }
                    });
            });
            let act_ref = scratch.prep.prepare(&fused, need_down_prep);
            self.down_w.matmul_single(act_ref, &mut proj);
            scratch.fused = fused;
        } else {
            let post: Vec<PreparedInput> = hidden
                .chunks_exact(h)
                .map(|x| PreparedInput::new_for(rmsnorm(x, mlp_norm, cfg.rms_eps), need_ffn_prep))
                .collect();
            let mut gate = vec![0.0f32; t * id];
            let mut up = vec![0.0f32; t * id];
            self.gate_w.matmul(&post, &mut gate);
            self.up_w.matmul(&post, &mut up);
            let act: Vec<PreparedInput> = gate
                .chunks_exact(id)
                .zip(up.chunks_exact(id))
                .map(|(g, u)| {
                    PreparedInput::new_for(
                        g.iter()
                            .zip(u)
                            .map(|(&g, &u)| {
                                let a = if use_gelu {
                                    gelu_tanh(g)
                                } else {
                                    g / (1.0 + (-g).exp())
                                };
                                a * u
                            })
                            .collect(),
                        need_down_prep,
                    )
                })
                .collect();
            self.down_w.matmul(&act, &mut proj);
        }
        if let Some(ref pfn) = self.post_ffn_norm {
            for row in proj.chunks_exact_mut(h) {
                rmsnorm_inplace(row, pfn, cfg.rms_eps);
            }
        }
        for (x, p) in hidden.iter_mut().zip(&proj) {
            *x += p;
        }
        scratch.q = q;
        scratch.k = k;
        scratch.v = v;
        scratch.attn = attn;
        scratch.proj = proj;
    }
}

/// Runs a stack of CPU layers over `hidden = [t, cfg.hidden]` (Hybrid overflow entry point).
/// Object-safe wrapper allowing GPU engines (e.g. `oktin-cuda`) to run hybrid CPU overflow
/// layers via `oktin_backend::HybridCpuOverflow` without depending on `oktin-core`.
pub struct CpuOverflowRunner {
    pub layers: Vec<CpuLayer>,
    pub cfg: CpuModelConfig,
    pub rope: Rope,
    pub scratch: CpuDecodeScratch,
}

impl oktin_backend::HybridCpuOverflow for CpuOverflowRunner {
    fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn forward_layers(&mut self, hidden: &mut [f32], pos: usize) {
        forward_layers_with_scratch(
            &mut self.layers,
            hidden,
            pos,
            &self.cfg,
            &self.rope,
            &mut self.scratch,
        );
    }

    fn clear_kv(&mut self) {
        for l in &mut self.layers {
            l.clear_and_shrink();
        }
        self.scratch.zeroize_and_clear();
    }

    fn truncate_kv(&mut self, new_len: usize, kv_dim: usize) {
        for l in &mut self.layers {
            l.truncate(new_len, kv_dim);
        }
    }
}

/// Reusable scratch buffers for CPU layer forward passes (eliminates per-layer heap allocs).
#[derive(Default)]
pub struct CpuDecodeScratch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    fused: Vec<f32>,
    pub(crate) hidden_buf: Vec<f32>,
    pub(crate) normed_buf: Vec<f32>,
    pub(crate) prep: PreparedScratch,
    pub(crate) seen_buf: Vec<u32>,
}

fn zeroize_vec_f32(buf: &mut Vec<f32>) {
    let cap = buf.capacity();
    if cap > 0 {
        buf.resize(cap, 0.0);
        oktin_protocol::zeroize_f32(buf);
    }
    buf.clear();
}

fn zeroize_vec_u32(buf: &mut Vec<u32>) {
    let cap = buf.capacity();
    if cap > 0 {
        buf.resize(cap, 0);
        oktin_protocol::zeroize_u32(buf);
    }
    buf.clear();
}

impl CpuDecodeScratch {
    pub fn zeroize_and_clear(&mut self) {
        for buf in [
            &mut self.q,
            &mut self.k,
            &mut self.v,
            &mut self.attn,
            &mut self.proj,
            &mut self.fused,
            &mut self.hidden_buf,
            &mut self.normed_buf,
        ] {
            zeroize_vec_f32(buf);
        }
        self.hidden_buf.shrink_to_fit();
        zeroize_vec_u32(&mut self.seen_buf);
        self.prep.zeroize_and_clear();
    }

    pub fn memory_bytes(&self) -> usize {
        (self.q.capacity()
            + self.k.capacity()
            + self.v.capacity()
            + self.attn.capacity()
            + self.proj.capacity()
            + self.fused.capacity()
            + self.hidden_buf.capacity()
            + self.normed_buf.capacity()
            + self.seen_buf.capacity())
            * 4
            + self.prep.memory_bytes()
    }
}

pub fn forward_layers(
    layers: &mut [CpuLayer],
    hidden: &mut [f32],
    start_pos: usize,
    cfg: &CpuModelConfig,
    rope: &Rope,
) {
    let mut scratch = CpuDecodeScratch::default();
    forward_layers_with_scratch(layers, hidden, start_pos, cfg, rope, &mut scratch);
}

pub fn forward_layers_with_scratch(
    layers: &mut [CpuLayer],
    hidden: &mut [f32],
    start_pos: usize,
    cfg: &CpuModelConfig,
    rope: &Rope,
    scratch: &mut CpuDecodeScratch,
) {
    // Enter the CPU Rayon pool once per forward pass (covering both CpuResidentEngine and
    // hybrid CpuOverflowRunner). Inner `run_in_cpu_pool` calls detect active pool membership.
    run_in_cpu_pool(|| {
        for layer in layers {
            layer.forward_with_scratch(hidden, start_pos, cfg, rope, scratch);
        }
    });
}

#[cfg(test)]
mod v014_arch_tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_bf16_attention_simd_matches_scalar() {
        if avx2_fma_token().is_none() {
            return;
        }
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
        };
        for n in [
            0usize, 1, 7, 8, 9, 15, 16, 17, 31, 64, 80, 96, 128, 131, 256,
        ] {
            let q: Vec<f32> = (0..n).map(|_| next()).collect();
            let kb: Vec<u16> = (0..n).map(|_| (next().to_bits() >> 16) as u16).collect();
            let scalar: f32 = q
                .iter()
                .zip(&kb)
                .map(|(&a, &b)| a * bf16_bits_to_f32(b))
                .sum();
            // SAFETY: AVX2+FMA checked above.
            let got = unsafe { bf16_dot_f32_avx2(&q, &kb) };
            assert!(
                (got - scalar).abs() <= 1e-4 * (1.0 + scalar.abs()),
                "dot n={n}: {got} vs {scalar}"
            );

            let (corr, w) = (0.37f32, 1.9f32);
            let mut o: Vec<f32> = (0..n).map(|_| next()).collect();
            let expect: Vec<f32> = o
                .iter()
                .zip(&kb)
                .map(|(&x, &b)| x * corr + w * bf16_bits_to_f32(b))
                .collect();
            // SAFETY: AVX2+FMA checked above.
            unsafe { bf16_scale_axpy_avx2(&mut o, corr, w, &kb) };
            for (i, (g, e)) in o.iter().zip(&expect).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-5 * (1.0 + e.abs()),
                    "axpy n={n} i={i}: {g} vs {e}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_attn_head_avx2_matches_scalar_with_softcap_and_nonfinite() {
        let Some(tok) = avx2_fma_token() else {
            return;
        };
        let mut seed = 0xCAFE_F00Du32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
        };
        for hd in [32usize, 33, 48, 64, 80, 96, 128, 256] {
            for softcap_v in [0.0f32, 30.0] {
                let seq = 37;
                let qh: Vec<f32> = (0..hd).map(|_| next()).collect();
                let mut kc: Vec<u16> = (0..seq * hd)
                    .map(|_| (next().to_bits() >> 16) as u16)
                    .collect();
                let vc: Vec<u16> = (0..seq * hd)
                    .map(|_| (next().to_bits() >> 16) as u16)
                    .collect();
                // Non-finite K elements (NaN and ±Inf) must be handled identically.
                kc[0] = (f32::NEG_INFINITY.to_bits() >> 16) as u16;
                kc[5 * hd] = (f32::NAN.to_bits() >> 16) as u16;
                kc[11 * hd] = (f32::INFINITY.to_bits() >> 16) as u16;
                let scale = 1.0 / (hd as f32).sqrt();
                let mut a = vec![0.0f32; hd];
                let mut b = vec![0.0f32; hd];
                attn_head(None, &qh, &kc, &vc, hd, seq, scale, softcap_v, &mut a);
                attn_head(Some(tok), &qh, &kc, &vc, hd, seq, scale, softcap_v, &mut b);
                assert!(a.iter().any(|&v| v != 0.0), "hd={hd} unexpectedly all zero");
                for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                    assert!(x.is_finite() && y.is_finite(), "hd={hd} i={i}");
                    assert!(
                        (x - y).abs() <= 2e-4 * (1.0 + x.abs()),
                        "hd={hd} softcap={softcap_v} i={i}: {x} vs {y}"
                    );
                }
            }
        }
        // seq == 0 and all-NaN scores must match between scalar and AVX2 paths.
        let hd = 32;
        let qh = vec![1.0f32; hd];
        let kc_nan = vec![(f32::NAN.to_bits() >> 16) as u16; 4 * hd];
        let vc = vec![f32_to_bf16_bits(1.0); 4 * hd];
        for seq in [0usize, 4] {
            let mut a = vec![0.0f32; hd];
            let mut b = vec![0.0f32; hd];
            attn_head(None, &qh, &kc_nan, &vc, hd, seq, 0.25, 0.0, &mut a);
            attn_head(Some(tok), &qh, &kc_nan, &vc, hd, seq, 0.25, 0.0, &mut b);
            assert_eq!(a, b, "seq={seq} zero/all-nan mismatch");
        }
    }

    #[test]
    fn test_cpu_layer_forward_gqa_prefill_decode_and_prefix_truncate() {
        let (hidden, q_dim, kv_dim, inter_dim) = (16usize, 16, 8, 8);
        let (n_h, n_kv, hd) = (4usize, 2, 4);
        let cfg = CpuModelConfig {
            hidden,
            q_dim,
            kv_dim,
            inter_dim,
            vocab: 32,
            num_heads: n_h,
            num_kv_heads: n_kv,
            head_dim: hd,
            rotary_dim: hd,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq: 32,
            rmsnorm_unit_offset: false,
            scale_embeddings: false,
            use_gelu_tanh: false,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            is_moe: false,
        };
        let rope = Rope::new(hd, cfg.rope_theta);
        let make_w = |rows: usize, cols: usize, seed: usize| -> HostWeight {
            let bytes: Vec<u8> = (0..rows * cols)
                .map(|i| (((i + seed) % 7) as f32 - 3.0) * 0.08)
                .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            HostWeight::from_bf16_with_tier(&bytes, rows, cols, None)
        };
        let make_layer = || CpuLayer {
            in_norm: vec![1.0f32; hidden],
            q_w: make_w(q_dim, hidden, 1),
            q_b: None,
            q_norm: None,
            k_w: make_w(kv_dim, hidden, 2),
            k_b: None,
            k_norm: None,
            v_w: make_w(kv_dim, hidden, 3),
            v_b: None,
            o_w: make_w(hidden, q_dim, 4),
            post_norm: vec![1.0f32; hidden],
            pre_ffn_norm: None,
            post_ffn_norm: None,
            gate_w: make_w(inter_dim, hidden, 5),
            up_w: make_w(inter_dim, hidden, 6),
            down_w: make_w(hidden, inter_dim, 7),
            moe: None,
            kv: HeadMajorKv::default(),
        };
        let input: Vec<f32> = (0..4 * hidden)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
            .collect();

        // Fresh prefill of 4 tokens.
        let mut l_ref = make_layer();
        let mut s_ref = CpuDecodeScratch::default();
        let mut h_ref = input.clone();
        l_ref.forward_with_scratch(&mut h_ref, 0, &cfg, &rope, &mut s_ref);

        // Prefill 4, truncate to 1, re-run positions 1..4 via 1-token decode steps.
        let mut l_re = make_layer();
        let mut s_re = CpuDecodeScratch::default();
        let mut h_pre = input.clone();
        l_re.forward_with_scratch(&mut h_pre, 0, &cfg, &rope, &mut s_re);
        l_re.truncate(1, kv_dim);
        for p in 1..4 {
            let mut h_tok = input[p * hidden..(p + 1) * hidden].to_vec();
            l_re.forward_with_scratch(&mut h_tok, p, &cfg, &rope, &mut s_re);
            let expect = &h_ref[p * hidden..(p + 1) * hidden];
            for (i, (&g, &e)) in h_tok.iter().zip(expect.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-4 * (1.0 + e.abs()),
                    "pos={p} i={i}: got={g} ref={e}"
                );
            }
        }
    }

    #[test]
    fn test_head_major_kv_truncate_append_clear_and_reshape() {
        let (n_kv, hd, kvd) = (3usize, 8usize, 24usize);
        let rows = |t: usize, base: f32| -> Vec<f32> {
            (0..t * kvd).map(|i| base + i as f32 * 0.25).collect()
        };
        let (k4, v4) = (rows(4, 1.0), rows(4, -3.0));

        let mut fresh = HeadMajorKv::default();
        fresh.ensure(n_kv, hd, 64);
        assert!(fresh.bytes() > 0);
        fresh.append(4, kvd, &k4, &v4);

        // truncate(prefix) then re-append the same tail must equal a fresh fill.
        let mut reused = HeadMajorKv::default();
        reused.ensure(n_kv, hd, 64);
        reused.append(4, kvd, &k4, &v4);
        reused.truncate(1);
        assert!(reused.k.iter().all(|c| c.len() == hd));
        reused.ensure(n_kv, hd, 64);
        reused.append(3, kvd, &k4[kvd..], &v4[kvd..]);
        assert_eq!(reused.k, fresh.k);
        assert_eq!(reused.v, fresh.v);

        // Layout: head h, position p occupies [p*hd..(p+1)*hd] of that head's column.
        let expect = f32_to_bf16_bits(k4[2 * kvd + hd + 3]);
        assert_eq!(fresh.k[1][2 * hd + 3], expect);

        // truncate beyond length is a no-op; clear keeps the head count; shrink releases memory.
        fresh.truncate(100);
        assert_eq!(fresh.k[0].len(), 4 * hd);
        fresh.clear(false);
        assert_eq!(fresh.k.len(), n_kv);
        assert!(fresh.k.iter().all(|c| c.is_empty()));
        assert!(fresh.v.iter().all(|c| c.is_empty()));
        assert!(fresh.bytes() > 0);
        fresh.clear(true);
        assert_eq!(fresh.bytes(), 0);
        fresh.ensure(n_kv, hd, 64);
        assert!(fresh.bytes() > 0);

        // A shape change discards stale contents instead of misindexing them.
        reused.ensure(2, 16, 64);
        assert_eq!(reused.k.len(), 2);
        assert!(reused.k.iter().all(|c| c.is_empty()));
        assert!(reused.v.iter().all(|c| c.is_empty()));

        // truncate before the first ensure is a harmless no-op.
        HeadMajorKv::default().truncate(5);
    }

    #[test]
    fn test_gelu_tanh_and_softcap() {
        let g = gelu_tanh(0.0);
        assert!(g.abs() < 1e-6);
        let g_pos = gelu_tanh(1.0);
        assert!((g_pos - 0.841_192).abs() < 1e-3, "got {g_pos}");
        let sc = softcap(1000.0, 30.0);
        assert!((sc - 30.0).abs() < 1e-4, "got {sc}");
        assert_eq!(softcap(12.5, 0.0), 12.5);
    }

    #[test]
    fn test_sparse_moe_topk_routing_and_norm() {
        let hidden = 4;
        let inter = 2;
        let zero_bf16 = vec![0u8; hidden * inter * 2];
        let ones_bf16: Vec<u8> = [1.0f32; 8]
            .iter()
            .flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes())
            .collect();
        let down_ones: Vec<u8> = [0.5f32; 8]
            .iter()
            .flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes())
            .collect();
        let make_ex = |w: &[u8], d: &[u8]| CpuMoeExpert {
            gate_w: HostWeight::from_bf16_with_tier(w, inter, hidden, None),
            up_w: HostWeight::from_bf16_with_tier(w, inter, hidden, None),
            down_w: HostWeight::from_bf16_with_tier(d, hidden, inter, None),
        };
        // Router strongly selects experts 1 and 2 over expert 0
        let router = vec![
            -10.0, 0.0, 0.0, 0.0, // expert 0
            10.0, 0.0, 0.0, 0.0, // expert 1
            9.0, 0.0, 0.0, 0.0, // expert 2
        ];
        let moe = CpuMoeBlock {
            router,
            num_experts: 3,
            hidden,
            top_k: 2,
            norm_topk_prob: true,
            experts: vec![
                make_ex(&zero_bf16, &zero_bf16),
                make_ex(&ones_bf16, &down_ones),
                make_ex(&ones_bf16, &down_ones),
            ],
        };
        let (out, probs) = moe.forward_token(&[1.0, 0.0, 0.0, 0.0], false);
        assert_eq!(probs.len(), 2);
        assert_eq!(probs[0].0, 1);
        assert_eq!(probs[1].0, 2);
        let sum_p: f32 = probs.iter().map(|(_, p)| *p).sum();
        assert!((sum_p - 1.0).abs() < 1e-5);
        assert!(out.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    #[test]
    fn supports_unprefixed_layers_tensor_names() {
        use oktin_loader::{LoaderError, ModelFormat, ModelMetadata, TensorDtype, TensorEntry};

        struct MockLoader {
            meta: ModelMetadata,
            entries: Vec<TensorEntry>,
            data: Vec<u8>,
        }
        impl ModelFormatLoader for MockLoader {
            fn format(&self) -> ModelFormat {
                ModelFormat::SafeTensors
            }
            fn metadata(&self) -> &ModelMetadata {
                &self.meta
            }
            fn tensor_entries(&self) -> &[TensorEntry] {
                &self.entries
            }
            fn weights_slice(&self, name: &str) -> Result<&[u8], LoaderError> {
                let e = self
                    .entries
                    .iter()
                    .find(|e| e.name == name)
                    .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
                let start = e.data_offset as usize;
                Ok(&self.data[start..start + e.byte_len])
            }
            fn advise_tensor(&self, _name: &str, _hint: AdviceHint) -> Result<(), LoaderError> {
                Ok(())
            }
        }

        let hidden = 8usize;
        let inter = 16usize;
        let kv_dim = 4usize;
        let mut data = Vec::new();
        let mut entries = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>| {
            let n_elem: usize = shape.iter().product();
            let byte_len = n_elem * 2;
            let offset = data.len() as u64;
            data.resize(data.len() + byte_len, 0u8);
            entries.push(TensorEntry {
                name: name.to_string(),
                dtype: TensorDtype::BF16,
                shape,
                data_offset: offset,
                byte_len,
                quant_meta: None,
            });
        };
        push("embed_tokens.weight", vec![32, hidden]);
        push("layers.0.input_layernorm.weight", vec![hidden]);
        push("layers.0.self_attn.q_proj.weight", vec![hidden, hidden]);
        push("layers.0.self_attn.k_proj.weight", vec![kv_dim, hidden]);
        push("layers.0.self_attn.v_proj.weight", vec![kv_dim, hidden]);
        push("layers.0.self_attn.o_proj.weight", vec![hidden, hidden]);
        push("layers.0.post_attention_layernorm.weight", vec![hidden]);
        push("layers.0.mlp.gate_proj.weight", vec![inter, hidden]);
        push("layers.0.mlp.up_proj.weight", vec![inter, hidden]);
        push("layers.0.mlp.down_proj.weight", vec![hidden, inter]);
        push("norm.weight", vec![hidden]);

        let loader = MockLoader {
            meta: ModelMetadata {
                format: ModelFormat::SafeTensors,
                model_type: "qwen3".to_string(),
                hidden_size: hidden as u32,
                layer_count: 1,
                vocab_size: 32,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                intermediate_size: inter as u32,
                ..ModelMetadata::default()
            },
            entries,
            data,
        };

        let cfg = CpuModelConfig::from_loader(&loader, 16)
            .expect("unprefixed layers.* config must parse");
        assert_eq!(cfg.hidden, hidden);
        assert_eq!(cfg.q_dim, hidden);
        assert_eq!(cfg.kv_dim, kv_dim);
        assert_eq!(cfg.inter_dim, inter);
        let layer = CpuLayer::load(&loader, 0, false).expect("unprefixed layer 0 must load");
        assert_eq!(layer.in_norm.len(), hidden);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_avx2_q8_eo_pack_and_4row_dot_parity() {
        if !has_avx2_fma() {
            return;
        }
        let in_dim = 256usize;
        let out_dim = 19usize; // exercises 4-row tiles AND 3-row tail
        let n_groups = in_dim / Q4_GROUP_SIZE;
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i * 37) as f32 * 0.13).sin() * 2.3)
            .collect();

        // Scalar reference pack
        let mut ref_eo = vec![0i8; n_groups * Q4_GROUP_SIZE];
        let mut ref_s = vec![0.0f32; n_groups];
        let mut ref_b = vec![0.0f32; n_groups];
        for g in 0..n_groups {
            let base = g * Q4_GROUP_SIZE;
            let max_abs = x[base..base + Q4_GROUP_SIZE]
                .iter()
                .fold(0.0f32, |m, v| m.max(v.abs()));
            let (scale, inv) = if max_abs.is_finite()
                && (Q8_MIN_NORMAL_GROUP..=Q8_MAX_FINITE_GROUP).contains(&max_abs)
            {
                (max_abs * (1.0 / 127.0), 127.0 / max_abs)
            } else {
                (0.0, 0.0)
            };
            let mut sq = 0i32;
            for k in 0..32 {
                let qe = (x[base + 2 * k] * inv)
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i8;
                let qo = (x[base + 2 * k + 1] * inv)
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i8;
                ref_eo[base + k] = qe;
                ref_eo[base + 32 + k] = qo;
                sq += qe as i32 + qo as i32;
            }
            ref_s[g] = scale;
            ref_b[g] = -8.0 * (sq as f32) * scale;
        }

        let mut got_eo = vec![0i8; n_groups * Q4_GROUP_SIZE];
        let mut got_s = vec![0.0f32; n_groups];
        let mut got_b = vec![0.0f32; n_groups];
        // SAFETY: `has_avx2_fma()` checked at test entry; buffers sized for `n_groups`.
        unsafe { pack_q8_eo_avx2(&x, n_groups, &mut got_eo, &mut got_s, &mut got_b) };
        assert_eq!(got_eo, ref_eo, "AVX2 q8_eo byte order mismatch");
        for g in 0..n_groups {
            assert!((got_s[g] - ref_s[g]).abs() < 1e-6);
            assert!((got_b[g] - ref_b[g]).abs() < 1e-4);
        }

        // Edge float inputs: 0.0, -0.0, tiny-normal 1e-37, subnormal 1e-40, f32::MAX, +/-Inf, NaN, .5 ties
        let mut edge = [0.0f32; Q4_GROUP_SIZE];
        let mut e_eo = [0i8; Q4_GROUP_SIZE];
        let mut e_s = [0.0f32; 1];
        let mut e_b = [0.0f32; 1];
        for bad in [
            0.0f32,
            -0.0,
            1e-37,
            1e-40,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            edge.fill(0.0);
            edge[0] = bad;
            edge[1] = bad;
            // SAFETY: AVX2+FMA checked; 1 group of 64 elements.
            unsafe { pack_q8_eo_avx2(&edge, 1, &mut e_eo, &mut e_s, &mut e_b) };
            assert!(
                e_eo.iter().all(|&b| b == 0),
                "bad={bad} leaked non-zero q8_eo"
            );
            assert_eq!(e_s[0], 0.0);
            assert_eq!(e_b[0], 0.0);
        }
        // NaN lane inside finite group must map to 0, never -127.
        edge.fill(0.0);
        edge[0] = 2.0;
        edge[2] = f32::NAN;
        edge[3] = -1.0;
        // SAFETY: AVX2+FMA checked; 1 group of 64 elements.
        unsafe { pack_q8_eo_avx2(&edge, 1, &mut e_eo, &mut e_s, &mut e_b) };
        assert_eq!(e_eo[0], 127);
        assert_eq!(e_eo[1], 0, "NaN lane must pack to 0, not -127");
        assert_eq!(e_eo[33], -64, ".5 tie must round-to-even (-63.5 -> -64)");

        // Even-adjacent half-ties distinguish round-to-even from ties-away-from-zero (`.round()`).
        // max_abs = 127.0 => inv_scale = 1.0: 0.5 -> 0 (not 1), -2.5 -> -2 (not -3).
        edge.fill(0.0);
        edge[0] = 127.0;
        edge[1] = 0.5;
        edge[2] = -2.5;
        // SAFETY: AVX2+FMA checked; 1 group of 64 elements.
        unsafe { pack_q8_eo_avx2(&edge, 1, &mut e_eo, &mut e_s, &mut e_b) };
        assert_eq!(e_eo[0], 127);
        assert_eq!(e_eo[32], 0, "0.5 must round-to-even to 0 (not 1)");
        assert_eq!(e_eo[1], -2, "-2.5 must round-to-even to -2 (not -3)");
        assert!(e_s[0].is_finite() && e_b[0].is_finite());

        // Non-cancelling large finite group at Q8_MAX_FINITE_GROUP keeps scale and q8_bias finite.
        edge.fill(Q8_MAX_FINITE_GROUP);
        // SAFETY: AVX2+FMA checked; 1 group of 64 elements.
        unsafe { pack_q8_eo_avx2(&edge, 1, &mut e_eo, &mut e_s, &mut e_b) };
        assert!(e_eo.iter().all(|&b| b == 127));
        assert!(e_s[0].is_finite() && e_b[0].is_finite());

        // Q4_G64 matvec parity across 4-row tiles + tail (out_dim = 19) and small tails (1, 2, 3, 4)
        let raw_bf16: Vec<u8> = (0..out_dim * in_dim)
            .flat_map(|i| f32_to_bf16_bits(((i * 17 + 3) as f32 * 0.07).cos() * 0.5).to_le_bytes())
            .collect();
        let w = HostWeight::from_bf16(&raw_bf16, out_dim, in_dim, true);
        let HostWeight::Q4(ref m) = w else {
            panic!("expected Q4");
        };
        let prep = PreparedInput::new(x.clone());
        let mut got = vec![0.0f32; out_dim];
        w.matmul_single(prep.as_ref(), &mut got);

        let mut dot_ab = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let ppr = in_dim / 2;
        for (r, &gval) in got.iter().enumerate() {
            let ref_val = dot_q4_g64_row(
                &m.packed[r * ppr..(r + 1) * ppr],
                &m.scales[r * n_groups..(r + 1) * n_groups],
                &x,
            );
            let max_err = (gval - ref_val).abs();
            assert!(
                max_err < 0.08 * (1.0 + ref_val.abs()),
                "row {r}: got={gval} ref={ref_val} err={max_err}"
            );
            dot_ab += gval as f64 * ref_val as f64;
            na += gval as f64 * gval as f64;
            nb += ref_val as f64 * ref_val as f64;
        }
        let cos = dot_ab / (na * nb).sqrt().max(1e-12);
        assert!(cos >= 0.9999, "cosine similarity too low: {cos}");

        // Batched matmul (t = 2, all_q8 = true) exercises AVX2 4-row + tail path.
        let xs_q8 = [
            PreparedInput::new(x.clone()),
            PreparedInput::new(x.iter().map(|v| -v * 0.5).collect()),
        ];
        let mut batched_q8 = vec![0.0f32; xs_q8.len() * out_dim];
        w.matmul(&xs_q8, &mut batched_q8);
        for (r, &single_val) in got.iter().enumerate() {
            assert!((batched_q8[r] - single_val).abs() < 1e-4);
            assert!((batched_q8[out_dim + r] - (-0.5 * single_val)).abs() < 0.05);
        }

        // Non-collinear odd batch (t = 5) exercises 2x2 pairs + odd-t/row tail.
        let xs_5: Vec<PreparedInput> = (0..5)
            .map(|j| {
                PreparedInput::new(
                    x.iter()
                        .enumerate()
                        .map(|(k, &v)| {
                            v * (0.3 + 0.2 * j as f32) + ((j * 31 + k) as f32 * 0.05).sin() * 0.1
                        })
                        .collect(),
                )
            })
            .collect();
        for t_check in [1usize, 3, 5] {
            let mut batched = vec![0.0f32; t_check * out_dim];
            w.matmul(&xs_5[..t_check], &mut batched);
            for (j, xj) in xs_5[..t_check].iter().enumerate() {
                let mut single = vec![0.0f32; out_dim];
                w.matmul_single(xj.as_ref(), &mut single);
                for r in 0..out_dim {
                    assert!(
                        (batched[j * out_dim + r] - single[r]).abs() < 1e-4,
                        "t={t_check} j={j} r={r}: got={} ref={}",
                        batched[j * out_dim + r],
                        single[r]
                    );
                }
            }
        }

        // Exercise the parallel transpose branch (od * t >= 32 * 1024 && t >= 4) with odd od/t.
        let (big_od, big_t, big_id) = (1027usize, 33usize, 64usize);
        let big_raw: Vec<u8> = (0..big_od * big_id)
            .flat_map(|i| f32_to_bf16_bits(((i % 13) as f32 - 6.0) * 0.05).to_le_bytes())
            .collect();
        let big_w = HostWeight::from_bf16(&big_raw, big_od, big_id, true);
        let big_xs: Vec<PreparedInput> = (0..big_t)
            .map(|j| {
                PreparedInput::new(
                    (0..big_id)
                        .map(|k| ((j * 17 + k * 3) as f32 * 0.03).cos())
                        .collect(),
                )
            })
            .collect();
        let mut big_out = vec![0.0f32; big_od * big_t];
        big_w.matmul(&big_xs, &mut big_out);
        for j in [0usize, 1, 16, big_t - 1] {
            let mut single = vec![0.0f32; big_od];
            big_w.matmul_single(big_xs[j].as_ref(), &mut single);
            for r in [0usize, 1, 513, big_od - 1] {
                assert!(
                    (big_out[j * big_od + r] - single[r]).abs() < 1e-4,
                    "big transpose j={j} r={r}: got={} ref={}",
                    big_out[j * big_od + r],
                    single[r]
                );
            }
        }

        // Mixed batch with new_plain exercises scalar fallback cleanly.
        let xs_plain = [
            PreparedInput::new(x.clone()),
            PreparedInput::new_plain(x.clone()),
        ];
        let mut batched_plain = vec![0.0f32; xs_plain.len() * out_dim];
        w.matmul(&xs_plain, &mut batched_plain);
        for r in 0..out_dim {
            let ref_val = dot_q4_g64_row(
                &m.packed[r * ppr..(r + 1) * ppr],
                &m.scales[r * n_groups..(r + 1) * n_groups],
                &x,
            );
            assert!((batched_plain[r] - got[r]).abs() < 1e-4);
            assert!((batched_plain[out_dim + r] - ref_val).abs() < 1e-4);
        }

        // Empty batch guard (t == 0) must be a no-op, not panic.
        w.matmul(&[], &mut []);

        // Small out_dim boundary cases (1, 2, 3, 4)
        for small_od in 1..=4 {
            let sw =
                HostWeight::from_bf16(&raw_bf16[..small_od * in_dim * 2], small_od, in_dim, true);
            let mut sout = vec![0.0f32; small_od];
            sw.matmul_single(prep.as_ref(), &mut sout);
            for (r, &sv) in sout.iter().enumerate() {
                assert!((sv - got[r]).abs() < 1e-4, "small_od={small_od} row={r}");
            }
        }
    }

    #[test]
    fn test_physical_cores_info_sanity() {
        let (cores, _) = physical_cores_info();
        assert!(cores >= 1);
    }
}

/// Applies the same CTRL-style repetition penalty as the CUDA kernel using a reusable buffer.
pub(crate) fn apply_repetition_penalty_with_scratch(
    logits: &mut [f32],
    recent: &[u32],
    penalty: f32,
    seen_buf: &mut Vec<u32>,
) {
    seen_buf.clear();
    seen_buf.extend_from_slice(recent);
    seen_buf.sort_unstable();
    seen_buf.dedup();
    for &tok in seen_buf.iter() {
        if let Some(v) = logits.get_mut(tok as usize) {
            *v = if *v > 0.0 { *v / penalty } else { *v * penalty };
        }
    }
}

mod cpu_resident;
pub use cpu_resident::CpuResidentEngine;
