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
#[cfg(test)]
use oktin_quant::quant::dot_q4_g64_row;
use oktin_quant::quant::{Q4_GROUP_SIZE, Q4Matrix};
use oktin_quant::quant_ladder::{LadderMatrix, QuantTier};
use rayon::prelude::*;
use std::sync::OnceLock;

mod cpu_paged;
pub mod cpu_pool;
use cpu_paged::{CpuPagedCache, CpuPagedLayer, SensitiveF32, SensitiveInputs};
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

/// Active CPU SIMD kernel tier selected by `OKTIN_CPU_TIER=auto|avx512|avx2|scalar`
/// (with a cached `< 1 s` microbenchmark guarding against AVX-512 downclocking).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuSimdTier {
    Avx512Vnni16Row,
    Avx512f,
    Avx2Fma,
    Scalar,
}

/// Returns the cached CPU SIMD tier for this process.
#[inline]
pub fn selected_cpu_tier() -> CpuSimdTier {
    static TIER: OnceLock<CpuSimdTier> = OnceLock::new();
    *TIER.get_or_init(|| {
        let mode = std::env::var("OKTIN_CPU_TIER")
            .unwrap_or_default()
            .to_ascii_lowercase();
        #[cfg(target_arch = "x86_64")]
        {
            let vnni = has_avx512_vnni();
            let avx512 = has_avx512f();
            let avx2 = has_avx2_fma();
            match mode.as_str() {
                "scalar" => CpuSimdTier::Scalar,
                "avx2" => {
                    if avx2 {
                        CpuSimdTier::Avx2Fma
                    } else {
                        CpuSimdTier::Scalar
                    }
                }
                "avx512" => {
                    if vnni {
                        CpuSimdTier::Avx512Vnni16Row
                    } else if avx512 {
                        CpuSimdTier::Avx512f
                    } else if avx2 {
                        CpuSimdTier::Avx2Fma
                    } else {
                        CpuSimdTier::Scalar
                    }
                }
                _ => {
                    if vnni && avx2 {
                        auto_bench_vnni_vs_avx2()
                    } else if vnni {
                        CpuSimdTier::Avx512Vnni16Row
                    } else if avx512 {
                        CpuSimdTier::Avx512f
                    } else if avx2 {
                        CpuSimdTier::Avx2Fma
                    } else {
                        CpuSimdTier::Scalar
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = mode;
            CpuSimdTier::Scalar
        }
    })
}

/// Cached sub-1s microbenchmark comparing AVX-512 VNNI 16-row vs AVX2 8-row on `[N=512, K=1024]`.
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn auto_bench_vnni_vs_avx2() -> CpuSimdTier {
    const N: usize = 512;
    const K: usize = 1024;
    const ITERS: usize = 8;
    let mut raw = vec![0u8; N * K * 2];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37).wrapping_add(13)) & 0x7F) as u8;
    }
    let Some(mut m16) = Q4Matrix::from_bf16_bytes(&raw, N, K) else {
        return CpuSimdTier::Avx2Fma;
    };
    let mut m4 = m16.clone();
    m16.repack_16row_tiles();
    m4.repack_4row_tiles();
    let xv: Vec<f32> = (0..K).map(|i| ((i % 31) as f32 - 15.0) * 0.02).collect();
    let prep = PreparedInput::new_for(xv, true);
    let xr = prep.as_ref();
    let mut out16 = [0.0f32; 16];
    let mut out8 = [0.0f32; 8];

    let t_vnni = std::time::Instant::now();
    for _ in 0..ITERS {
        let mut r = 0usize;
        while r < N {
            // SAFETY: AVX-512 VNNI verified by caller, `m16.tiled_16row`, `r % 16 == 0`, `N % 16 == 0`.
            unsafe { dot_q4_16rows_avx512_vnni(q4_view(&m16), r, q8_view(xr), &mut out16) };
            std::hint::black_box(&out16);
            r += 16;
        }
    }
    let vnni_ns = t_vnni.elapsed().as_nanos();

    let t_avx2 = std::time::Instant::now();
    for _ in 0..ITERS {
        let mut r = 0usize;
        while r < N {
            // SAFETY: AVX2+FMA verified by caller, `m4.tiled_4row`, `r % 8 == 0`, `N % 8 == 0`.
            unsafe { dot_q4_g64_avx2_8rows(q4_view(&m4), r, q8_view(xr), &mut out8) };
            std::hint::black_box(&out8);
            r += 8;
        }
    }
    let avx2_ns = t_avx2.elapsed().as_nanos();

    if vnni_ns <= avx2_ns {
        CpuSimdTier::Avx512Vnni16Row
    } else {
        CpuSimdTier::Avx2Fma
    }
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

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn q4_view(m: &Q4Matrix) -> oktin_kernels_cpu::Q4MatrixView<'_> {
    oktin_kernels_cpu::Q4MatrixView {
        packed: &m.packed,
        scales: &m.scales,
        in_dim: m.in_dim,
        out_dim: m.out_dim,
        tiled_4row: m.tiled_4row,
        tiled_16row: m.tiled_16row,
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn q8_view(x: PreparedInputRef<'_>) -> oktin_kernels_cpu::Q8InputView<'_> {
    oktin_kernels_cpu::Q8InputView {
        q8_eo: x.q8_eo,
        q8_scales: x.q8_scales,
        #[cfg(target_arch = "x86_64")]
        q8_bias: x.q8_bias,
        #[cfg(target_arch = "aarch64")]
        q8_bias: &[],
    }
}

use oktin_kernels_cpu::elem::attn_head_body;
#[cfg(target_arch = "x86_64")]
use oktin_kernels_cpu::elem::{
    attn_gqa_group_avx2, attn_head_avx2, rmsnorm_scale_avx2, rmsnorm_scale_inplace_avx2,
    silu_mul_inplace_avx2, softcap_slice_inplace_avx2, sum_sq_f64_avx2,
};
#[cfg(all(test, target_arch = "x86_64"))]
use oktin_kernels_cpu::elem::{bf16_dot_f32_avx2, bf16_scale_axpy_avx2, fast_exp_softmax_ps_avx2};
#[cfg(target_arch = "x86_64")]
use oktin_kernels_cpu::q4::{
    dot_q4_16rows_avx512_vnni, dot_q4_g64_avx2_2x2, dot_q4_g64_avx2_4rows,
    dot_q4_g64_avx2_4x2_tiled, dot_q4_g64_avx2_8rows, dot_q4_g64_avx2_q8, dot_q4_g64_avx512,
    dot_q4_g64_vnni, dot_q4_g64_vnni_4rows, dot_q4_g64_vnni_4x4, pack_q8_eo_avx2,
};
#[cfg(target_arch = "aarch64")]
use oktin_kernels_cpu::q4::{
    dot_q4_g64_aarch64_dotprod, dot_q4_g64_aarch64_dotprod_4rows_tiled,
    dot_q4_g64_aarch64_dotprod_4x4_tiled, dot_q4_g64_aarch64_neon,
};

/// Finite activation group magnitude bounds for Q8 packing:
/// - Lower bound (`1e-36`): keeps `127.0 / max_abs` well below `f32::MAX` (prevents `+Inf` / `NaN`).
/// - Upper bound (`1e35`): keeps `q8_bias = -8.0 * sum_q * (max_abs / 127.0)` finite
///   (`|sum_q| <= 64 * 127 = 8128`, so `|q8_bias| <= 512.0 * max_abs <= 5.12e37`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const Q8_MIN_NORMAL_GROUP: f32 = 1e-36;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const Q8_MAX_FINITE_GROUP: f32 = 1e35;

/// Returns a task row count rounded up to a multiple of 8 (for 8-row/2-tile SIMD streams and FFN `TILE = 256`).
#[inline]
fn aligned_rows_per_task(out_dim: usize, threads: usize) -> usize {
    (out_dim / (threads.max(1) * 4))
        .max(MIN_ROWS_PER_TASK)
        .next_multiple_of(8)
}

/// Executes single-token `Q`, `K`, and `V` projections inside a single flat Rayon parallel
/// barrier using one shared prepared activation `x` (`f32 -> q8_eo` packed once) with zero heap allocation.
fn run_qkv_single_fused(
    q_w: &HostWeight,
    k_w: &HostWeight,
    v_w: &HostWeight,
    x: PreparedInputRef<'_>,
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
) {
    assert_eq!(q.len(), q_w.out_dim());
    assert_eq!(k.len(), k_w.out_dim());
    assert_eq!(v.len(), v_w.out_dim());
    let total_rows = q.len() + k.len() + v.len();
    let rpt = aligned_rows_per_task(total_rows, cpu_threads());
    run_in_cpu_pool(|| {
        rayon::scope(|s| {
            for (ci, chunk) in q.chunks_mut(rpt).enumerate() {
                let r0 = ci * rpt;
                s.spawn(move |_| q_w.dot_chunk_1(r0, x, chunk));
            }
            for (ci, chunk) in k.chunks_mut(rpt).enumerate() {
                let r0 = ci * rpt;
                s.spawn(move |_| k_w.dot_chunk_1(r0, x, chunk));
            }
            for (ci, chunk) in v.chunks_mut(rpt).enumerate() {
                let r0 = ci * rpt;
                s.spawn(move |_| v_w.dot_chunk_1(r0, x, chunk));
            }
        });
    });
}

/// Executes single-token `gate_proj` + `up_proj` + SiLU/GELU activation inside a single Rayon
/// barrier using one shared prepared activation `x` (`f32 -> q8_eo` packed once) and L1-tiled `gbuf`.
fn run_gate_up_single_fused(
    gate_w: &HostWeight,
    up_w: &HostWeight,
    x: PreparedInputRef<'_>,
    use_gelu: bool,
    fused: &mut [f32],
) {
    assert_eq!(fused.len(), gate_w.out_dim());
    assert_eq!(fused.len(), up_w.out_dim());
    let rpt = aligned_rows_per_task(fused.len(), cpu_threads());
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
                    gate_w.dot_chunk_1(off, x, &mut gbuf[..len]);
                    up_w.dot_chunk_1(off, x, sub);
                    if !use_gelu {
                        #[cfg(target_arch = "x86_64")]
                        if has_avx2_fma() {
                            unsafe { silu_mul_inplace_avx2(sub, &gbuf[..len]) };
                            continue;
                        }
                    }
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
}

use oktin_kernels_cpu::bf16_to_f32;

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
    q.iter().zip(k).map(|(&a, &b)| a * bf16_to_f32(b)).sum()
}

/// Scalar `o[i] = o[i] * corr + w * bf16(v[i])` reference / fallback.
#[inline]
fn bf16_axpy_scalar(o: &mut [f32], corr: f32, w: f32, v: &[u16]) {
    for (x, &b) in o.iter_mut().zip(v) {
        *x = *x * corr + w * bf16_to_f32(b);
    }
}

/// Single-pass online softmax updating all `group` Q heads sharing one KV head simultaneously
/// so each cached BF16 K/V vector is loaded once per KV group instead of `group` times.
#[allow(clippy::too_many_arguments)]
fn attn_gqa_group(
    avx2: Option<Avx2FmaToken>,
    q_grp: &[f32],
    group: usize,
    kcol: &[u16],
    vcol: &[u16],
    hd: usize,
    seq: usize,
    scale: f32,
    attn_softcap: f32,
    out_grp: &mut [f32],
) {
    if group > 16 {
        for gi in 0..group {
            let qh = &q_grp[gi * hd..(gi + 1) * hd];
            let out_h = &mut out_grp[gi * hd..(gi + 1) * hd];
            attn_head(avx2, qh, kcol, vcol, hd, seq, scale, attn_softcap, out_h);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2.is_some() {
        // SAFETY: `avx2` token proves AVX2+FMA support and `group <= 16`.
        unsafe {
            attn_gqa_group_avx2(
                q_grp,
                group,
                kcol,
                vcol,
                hd,
                seq,
                scale,
                attn_softcap,
                out_grp,
            );
        }
        return;
    }
    let _ = avx2;
    let mut max_s = [f32::NEG_INFINITY; 16];
    let mut sum_exp = [0.0f32; 16];
    for p in 0..seq {
        let kh = &kcol[p * hd..(p + 1) * hd];
        let vh = &vcol[p * hd..(p + 1) * hd];
        for gi in 0..group {
            let qh = &q_grp[gi * hd..(gi + 1) * hd];
            let out_h = &mut out_grp[gi * hd..(gi + 1) * hd];
            let mut s = bf16_dot_scalar(qh, kh) * scale;
            if attn_softcap > 0.0 {
                s = softcap(s, attn_softcap);
            }
            if !s.is_finite() {
                continue;
            }
            if s > max_s[gi] {
                let corr = if max_s[gi].is_finite() {
                    (max_s[gi] - s).exp()
                } else {
                    0.0
                };
                sum_exp[gi] = sum_exp[gi] * corr + 1.0;
                bf16_axpy_scalar(out_h, corr, 1.0, vh);
                max_s[gi] = s;
            } else {
                let w = (s - max_s[gi]).exp();
                sum_exp[gi] += w;
                bf16_axpy_scalar(out_h, 1.0, w, vh);
            }
        }
    }
    for gi in 0..group {
        let inv = 1.0 / sum_exp[gi].max(1e-12);
        for o in out_grp[gi * hd..(gi + 1) * hd].iter_mut() {
            *o *= inv;
        }
    }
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
    /// Native BitNet b1.58 ternary weights (`{-1, 0, +1}`, 2 bits/weight + per-row absmean scale).
    Ternary158 {
        packed: Vec<u8>,
        scales: Vec<f32>,
        out_dim: usize,
        in_dim: usize,
    },
}

impl HostWeight {
    /// Builds a host weight from raw BF16 bytes, quantizing to `Q4_G64` when requested and possible.
    #[cold]
    #[inline(never)]
    pub fn from_bf16(raw: &[u8], out_dim: usize, in_dim: usize, use_q4: bool) -> Self {
        let tier = if use_q4 { Some(QuantTier::Q4G64) } else { None };
        Self::from_bf16_with_tier(raw, out_dim, in_dim, tier)
            .expect("invalid or truncated BF16 weight")
    }

    /// Builds a host weight using an explicit `.oktin` ladder tier (or BF16 when `None`).
    /// Keeps `Q4_G64` on `Q4Matrix` so AVX-512 VNNI / AVX2 / NEON fast paths stay untouched.
    #[cold]
    #[inline(never)]
    pub fn from_bf16_with_tier(
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
        tier: Option<QuantTier>,
    ) -> Result<Self, String> {
        let need = out_dim
            .checked_mul(in_dim)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| format!("BF16 weight size overflow ({out_dim}x{in_dim})"))?;
        if raw.len() < need {
            return Err(format!(
                "BF16 weight truncated: got {} bytes, need {need} ({out_dim}x{in_dim})",
                raw.len()
            ));
        }
        let raw = &raw[..need];
        match tier {
            Some(QuantTier::Q4G64) if in_dim.is_multiple_of(Q4_GROUP_SIZE) => {
                if let Some(m) = Q4Matrix::from_bf16_bytes(raw, out_dim, in_dim) {
                    return Ok(Self::Q4(m));
                }
            }
            Some(t) if in_dim.is_multiple_of(Q4_GROUP_SIZE) => {
                if let Some(m) = LadderMatrix::from_bf16_bytes(t, raw, out_dim, in_dim) {
                    return Ok(Self::Ladder(m));
                }
            }
            _ => {}
        }
        Ok(Self::Bf16 {
            data: raw.to_vec(),
            out_dim,
            in_dim,
        })
    }

    /// Converts this weight matrix into native BitNet b1.58 ternary format (`{-1, 0, +1}`)
    /// with per-row absmean scaling (`gamma = mean(|W|)`).
    pub fn to_ternary_158(&self) -> Self {
        if matches!(self, Self::Ternary158 { .. }) {
            return match self {
                Self::Ternary158 {
                    packed,
                    scales,
                    out_dim,
                    in_dim,
                } => Self::Ternary158 {
                    packed: packed.clone(),
                    scales: scales.clone(),
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                },
                _ => unreachable!(),
            };
        }
        let od = self.out_dim();
        let id = self.in_dim();
        let row_bytes = id.div_ceil(4);
        let mut packed = Vec::with_capacity(od * row_bytes);
        let mut scales = Vec::with_capacity(od);
        for r in 0..od {
            let row = self.row_f32(r);
            let mean_abs = if id == 0 {
                0.0
            } else {
                row.iter().map(|v| v.abs()).sum::<f32>() / id as f32
            };
            let scale = if mean_abs > 0.0 && mean_abs.is_finite() {
                mean_abs
            } else {
                1.0
            };
            let inv = 1.0 / scale;
            let mut cur = 0u8;
            for (c, &v) in row.iter().enumerate() {
                let code = if v.is_finite() {
                    match (v * inv).round().clamp(-1.0, 1.0) as i8 {
                        1 => 1u8,
                        -1 => 2u8,
                        _ => 0u8,
                    }
                } else {
                    0u8
                };
                cur |= code << ((c % 4) * 2);
                if c % 4 == 3 || c + 1 == id {
                    packed.push(cur);
                    cur = 0;
                }
            }
            scales.push(if mean_abs > 0.0 && mean_abs.is_finite() {
                scale
            } else {
                0.0
            });
        }
        Self::Ternary158 {
            packed,
            scales,
            out_dim: od,
            in_dim: id,
        }
    }

    #[inline]
    pub fn needs_q4_prep(&self) -> bool {
        matches!(self, Self::Q4(_))
    }

    /// Returns `true` when this host has a tiled-4 AVX2/VNNI or ARM64 dotprod kernel;
    /// on non-dotprod ARM64 NEON and AVX-512F-only hosts, row-major layout is kept.
    #[inline]
    fn use_q4_tiled4() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            has_avx512_vnni() || has_avx2_fma()
        }
        #[cfg(target_arch = "aarch64")]
        {
            has_aarch64_dotprod()
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            false
        }
    }

    /// Runtime invariant guard before entering `unsafe` SIMD Q4 dot kernels.
    #[inline]
    fn q4_buffers_valid(m: &Q4Matrix) -> bool {
        m.in_dim > 0
            && m.in_dim.is_multiple_of(Q4_GROUP_SIZE)
            && m.packed.len() >= m.out_dim.saturating_mul(m.in_dim / 2)
            && m.scales.len() >= m.out_dim.saturating_mul(m.in_dim / Q4_GROUP_SIZE)
    }

    /// Repacks `Q4_G64` weights into contiguous 4-row interleaved tiles in-place when supported
    /// by the host SIMD backend (no-op for other formats or non-AVX2/VNNI hosts).
    #[inline]
    pub fn repack_q4_4row_tiles(&mut self) {
        if !Self::use_q4_tiled4() {
            return;
        }
        if let Self::Q4(m) = self {
            m.repack_4row_tiles();
        }
    }

    /// Repacks `Q4_G64` weights using the auto-selected SIMD tier (`Tiled16Row` on AVX-512 VNNI
    /// hosts when `out_dim >= 16`, otherwise `Tiled4Row`).
    #[cold]
    #[inline(never)]
    pub fn repack_q4_auto_tiles(&mut self) {
        if !Self::use_q4_tiled4() {
            return;
        }
        if let Self::Q4(m) = self {
            if selected_cpu_tier() == CpuSimdTier::Avx512Vnni16Row && m.out_dim >= 16 {
                m.repack_16row_tiles();
            } else {
                m.repack_4row_tiles();
            }
        }
    }

    pub fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. } => *out_dim,
            Self::Q4(m) => m.out_dim,
            Self::Ladder(m) => m.out_dim,
            Self::Ternary158 { out_dim, .. } => *out_dim,
        }
    }

    pub fn in_dim(&self) -> usize {
        match self {
            Self::Bf16 { in_dim, .. } => *in_dim,
            Self::Q4(m) => m.in_dim,
            Self::Ladder(m) => m.in_dim,
            Self::Ternary158 { in_dim, .. } => *in_dim,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 { data, .. } => data.len(),
            Self::Q4(m) => m.memory_bytes(),
            Self::Ladder(m) => m.memory_bytes(),
            Self::Ternary158 { packed, scales, .. } => packed.len() + scales.len() * 4,
        }
    }

    /// Faults the existing resident weight pages in without changing their contents.
    fn touch_pages(&self) {
        match self {
            Self::Bf16 { data, .. } => touch_slice_pages(data),
            Self::Q4(matrix) => {
                touch_slice_pages(&matrix.packed);
                touch_slice_pages(&matrix.scales);
            }
            Self::Ladder(matrix) => touch_slice_pages(&matrix.blocks),
            Self::Ternary158 { packed, scales, .. } => {
                touch_slice_pages(packed);
                touch_slice_pages(scales);
            }
        }
    }

    #[inline]
    fn dot_row(&self, r: usize, x: PreparedInputRef<'_>) -> f32 {
        match self {
            Self::Q4(m) => {
                if !Self::q4_buffers_valid(m) || r >= m.out_dim {
                    return 0.0;
                }
                let ppr = m.in_dim / 2;
                let gpr = m.in_dim / Q4_GROUP_SIZE;
                #[cfg(target_arch = "x86_64")]
                if x.x.len() >= m.in_dim {
                    if has_avx512_vnni()
                        && x.q8_eo.len() >= m.in_dim
                        && x.q8_scales.len() >= gpr
                        && x.q8_bias.len() >= gpr
                    {
                        // SAFETY: AVX-512 VNNI availability and slice lengths verified.
                        return unsafe {
                            dot_q4_g64_vnni(q4_view(m), r, x.q8_eo, x.q8_scales, x.q8_bias)
                        };
                    }
                    if has_avx2_fma()
                        && x.q8_eo.len() >= m.in_dim
                        && x.q8_scales.len() >= gpr
                        && x.q8_bias.len() >= gpr
                    {
                        // SAFETY: AVX2+FMA availability (also covers non-VNNI AVX-512F+AVX2+FMA) and slice lengths verified.
                        return unsafe {
                            dot_q4_g64_avx2_q8(q4_view(m), r, x.q8_eo, x.q8_scales, x.q8_bias)
                        };
                    }
                    if !m.is_tiled_row(r)
                        && has_avx512f()
                        && x.even.len() >= ppr
                        && x.odd.len() >= ppr
                    {
                        let packed = &m.packed[r * ppr..(r + 1) * ppr];
                        let scales = &m.scales[r * gpr..(r + 1) * gpr];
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
                        // SAFETY: ARM64 dotprod availability, buffer bounds, and slice lengths verified.
                        return unsafe {
                            dot_q4_g64_aarch64_dotprod(q4_view(m), r, x.q8_eo, x.q8_scales)
                        };
                    }
                    if !m.is_tiled_row(r)
                        && has_aarch64_neon()
                        && x.even.len() >= ppr
                        && x.odd.len() >= ppr
                    {
                        let packed = &m.packed[r * ppr..(r + 1) * ppr];
                        let scales = &m.scales[r * gpr..(r + 1) * gpr];
                        // SAFETY: ARM64 NEON availability and slice lengths verified.
                        return unsafe { dot_q4_g64_aarch64_neon(packed, scales, x.even, x.odd) };
                    }
                }
                let _ = (ppr, gpr);
                m.dot_row_scalar(r, x.x)
            }
            Self::Ladder(m) => m.dot_row(r, x.x),
            Self::Bf16 { data, in_dim, .. } => {
                crate::dot_bf16_row(&data[r * in_dim * 2..(r + 1) * in_dim * 2], x.x)
            }
            Self::Ternary158 {
                packed,
                scales,
                in_dim,
                ..
            } => {
                let sc = scales[r];
                if sc == 0.0 {
                    return 0.0;
                }
                let row_bytes = in_dim.div_ceil(4);
                let row = &packed[r * row_bytes..(r + 1) * row_bytes];
                const LUT: [f32; 4] = [0.0, 1.0, -1.0, 0.0];
                let mut acc = 0.0f32;
                let mut c = 0usize;
                for &byte in row {
                    if c + 4 <= *in_dim {
                        acc += x.x[c] * LUT[(byte & 0x03) as usize]
                            + x.x[c + 1] * LUT[((byte >> 2) & 0x03) as usize]
                            + x.x[c + 2] * LUT[((byte >> 4) & 0x03) as usize]
                            + x.x[c + 3] * LUT[((byte >> 6) & 0x03) as usize];
                        c += 4;
                    } else {
                        let mut k = 0;
                        while c + k < *in_dim {
                            acc += x.x[c + k] * LUT[((byte >> (k * 2)) & 0x03) as usize];
                            k += 1;
                        }
                        break;
                    }
                }
                acc * sc
            }
        }
    }

    #[inline]
    fn dot_chunk_1(&self, r0: usize, x: PreparedInputRef<'_>, chunk: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if let Self::Q4(m) = self
            && Self::q4_buffers_valid(m)
        {
            let gpr = m.in_dim / Q4_GROUP_SIZE;
            let has_q8 =
                x.q8_eo.len() >= m.in_dim && x.q8_scales.len() >= gpr && x.q8_bias.len() >= gpr;
            let n = chunk.len();
            let tier = selected_cpu_tier();
            if tier == CpuSimdTier::Scalar {
                for (i, dst) in chunk.iter_mut().enumerate() {
                    *dst = m.dot_row_scalar(r0 + i, x.x);
                }
                return;
            }
            if has_q8 && tier == CpuSimdTier::Avx512Vnni16Row && has_avx512_vnni() {
                let mut i = 0usize;
                let full16 = m.out_dim & !15;
                if m.tiled_16row && (r0 & 15) == 0 {
                    while i + 16 <= n && r0 + i + 15 < full16 {
                        let mut tmp = [0.0f32; 16];
                        // SAFETY: AVX-512 VNNI verified, `m.tiled_16row`, `((r0 + i) & 15) == 0`,
                        // `r0 + i + 15 < (m.out_dim & !15)`, and `x` prepared for `m.in_dim`.
                        unsafe {
                            dot_q4_16rows_avx512_vnni(q4_view(m), r0 + i, q8_view(x), &mut tmp)
                        };
                        chunk[i..i + 16].copy_from_slice(&tmp);
                        i += 16;
                    }
                }
                while i + 4 <= n && r0 + i + 3 < m.out_dim {
                    let mut tmp = [0.0f32; 4];
                    // SAFETY: AVX-512 VNNI verified; `r0 + i + 3 < m.out_dim`.
                    unsafe { dot_q4_g64_vnni_4rows(q4_view(m), r0 + i, q8_view(x), &mut tmp) };
                    chunk[i..i + 4].copy_from_slice(&tmp);
                    i += 4;
                }
                while i < n {
                    let r = r0 + i;
                    // SAFETY: AVX-512 VNNI and slice lengths verified.
                    chunk[i] =
                        unsafe { dot_q4_g64_vnni(q4_view(m), r, x.q8_eo, x.q8_scales, x.q8_bias) };
                    i += 1;
                }
                return;
            }
            if has_q8 && has_avx2_fma() {
                let mut i = 0usize;
                let full_rows = m.out_dim & !3;
                if m.tiled_4row && (r0 & 7) == 0 {
                    while i + 8 <= n && r0 + i + 7 < full_rows {
                        let mut tmp = [0.0f32; 8];
                        // SAFETY: AVX2+FMA verified, `m.tiled_4row`, `((r0 + i) & 7) == 0`,
                        // `r0 + i + 7 < (m.out_dim & !3)`, and `x` prepared for `m.in_dim`.
                        unsafe { dot_q4_g64_avx2_8rows(q4_view(m), r0 + i, q8_view(x), &mut tmp) };
                        chunk[i..i + 8].copy_from_slice(&tmp);
                        i += 8;
                    }
                }
                while i + 4 <= n && r0 + i + 3 < m.out_dim {
                    let mut tmp = [0.0f32; 4];
                    // SAFETY: AVX2+FMA verified (also covers non-VNNI AVX-512F+AVX2+FMA); `r0 + i + 3 < m.out_dim`.
                    unsafe { dot_q4_g64_avx2_4rows(q4_view(m), r0 + i, q8_view(x), &mut tmp) };
                    chunk[i..i + 4].copy_from_slice(&tmp);
                    i += 4;
                }
                while i < n {
                    let r = r0 + i;
                    // SAFETY: AVX2+FMA and slice lengths verified.
                    chunk[i] = unsafe {
                        dot_q4_g64_avx2_q8(q4_view(m), r, x.q8_eo, x.q8_scales, x.q8_bias)
                    };
                    i += 1;
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let Self::Q4(m) = self
            && Self::q4_buffers_valid(m)
            && m.tiled_4row
            && (r0 & 3) == 0
            && has_aarch64_dotprod()
        {
            let gpr = m.in_dim / Q4_GROUP_SIZE;
            if x.q8_eo.len() >= gpr * Q4_GROUP_SIZE && x.q8_scales.len() >= gpr {
                let mut i = 0usize;
                let n = chunk.len();
                let full_rows = m.out_dim & !3;
                while i + 4 <= n && r0 + i + 3 < full_rows {
                    let mut tmp = [0.0f32; 4];
                    // SAFETY: ARM64 dotprod, `m.tiled_4row`, alignment, and slice lengths verified.
                    unsafe {
                        dot_q4_g64_aarch64_dotprod_4rows_tiled(
                            q4_view(m),
                            r0 + i,
                            q8_view(x),
                            &mut tmp,
                        )
                    };
                    chunk[i..i + 4].copy_from_slice(&tmp);
                    i += 4;
                }
                while i < n {
                    chunk[i] = self.dot_row(r0 + i, x);
                    i += 1;
                }
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if let Self::Ladder(m) = self {
            let mut i = 0usize;
            let n = chunk.len();
            while i + 4 <= n && r0 + i + 3 < m.out_dim {
                let mut tmp = [0.0f32; 4];
                m.dot_rows_4(r0 + i, x.x, &mut tmp);
                chunk[i..i + 4].copy_from_slice(&tmp);
                i += 4;
            }
            while i < n {
                chunk[i] = m.dot_row(r0 + i, x.x);
                i += 1;
            }
            return;
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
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
                m.dequant_row_into(r, out);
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
            Self::Ternary158 {
                packed,
                scales,
                in_dim,
                ..
            } => {
                let row_bytes = in_dim.div_ceil(4);
                let row = &packed[r * row_bytes..(r + 1) * row_bytes];
                let sc = scales[r];
                for c in 0..*in_dim {
                    out.push(match (row[c / 4] >> ((c % 4) * 2)) & 0x03 {
                        1 => sc,
                        2 => -sc,
                        _ => 0.0,
                    });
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

    /// Zero-allocation single-token matvec over a contiguous row slice `r0..r0 + out.len()`.
    pub fn matmul_single_rows(&self, r0: usize, x: PreparedInputRef<'_>, out: &mut [f32]) {
        assert!(r0.saturating_add(out.len()) <= self.out_dim());
        if out.is_empty() {
            return;
        }
        self.dot_chunk_1(r0, x, out);
    }

    /// Computes `out[t * out_dim + r] = W[r] · xs[t]` for every token `t`.
    ///
    /// Each weight row is streamed from RAM once and applied to all tokens while it sits in L1,
    /// which turns the prefill from `T` full weight sweeps into one.
    pub fn matmul(&self, xs: &[PreparedInput], out: &mut [f32]) {
        #[derive(Clone, Copy)]
        struct SendMutF32Ptr(*mut f32);
        // SAFETY: Each Rayon task writes strictly to disjoint column indices
        // `r in r0..(r0 + rows_in_chunk)` across all token rows `j in 0..t` (`out[j * od + r]`).
        unsafe impl Send for SendMutF32Ptr {}
        unsafe impl Sync for SendMutF32Ptr {}

        let t = xs.len();
        let od = self.out_dim();
        assert_eq!(out.len(), t * od);
        if t == 0 || od == 0 {
            return;
        }
        if t == 1 {
            self.matmul_single(xs[0].as_ref(), out);
            return;
        }

        let rows_per_task = aligned_rows_per_task(od, cpu_threads());
        let num_chunks = od.div_ceil(rows_per_task);
        let out_ptr = SendMutF32Ptr(out.as_mut_ptr());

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

        #[cfg(target_arch = "aarch64")]
        let aarch64_dotprod = if let Self::Q4(m) = self {
            let gpr = m.in_dim / Q4_GROUP_SIZE;
            has_aarch64_dotprod()
                && xs.iter().all(|x| {
                    let r = x.as_ref();
                    r.q8_eo.len() >= gpr * Q4_GROUP_SIZE && r.q8_scales.len() >= gpr
                })
        } else {
            false
        };

        run_in_cpu_pool(|| {
            (0..num_chunks).into_par_iter().for_each(|ci| {
                let r0 = ci * rows_per_task;
                let rows_in_chunk = (od - r0).min(rows_per_task);
                let ptr = out_ptr;
                let write_out = |j: usize, r: usize, val: f32| {
                    debug_assert!(j < t && r >= r0 && r < r0 + rows_in_chunk && r < od);
                    // SAFETY: `j < t` and `r` lies strictly within this task's disjoint column range.
                    unsafe { *ptr.0.add(j * od + r) = val };
                };
                let mut i = 0usize;

                #[cfg(target_arch = "x86_64")]
                if let Self::Q4(m) = self
                    && Self::q4_buffers_valid(m)
                {
                    if vnni {
                        while i + 4 <= rows_in_chunk && r0 + i + 3 < m.out_dim {
                            let mut j = 0usize;
                            while j + 4 <= t {
                                let mut tmp4x4 = [[0.0f32; 4]; 4];
                                // SAFETY: AVX-512 VNNI and `all_q8` verified; `r0 + i + 3 < m.out_dim`, `j + 3 < t`.
                                unsafe {
                                    dot_q4_g64_vnni_4x4(
                                        q4_view(m),
                                        r0 + i,
                                        [
                                            q8_view(xs[j].as_ref()),
                                            q8_view(xs[j + 1].as_ref()),
                                            q8_view(xs[j + 2].as_ref()),
                                            q8_view(xs[j + 3].as_ref()),
                                        ],
                                        &mut tmp4x4,
                                    )
                                };
                                for (k, row_vals) in tmp4x4.iter().enumerate() {
                                    for (c, &v) in row_vals.iter().enumerate() {
                                        write_out(j + c, r0 + i + k, v);
                                    }
                                }
                                j += 4;
                            }
                            while j < t {
                                let mut tmp4 = [0.0f32; 4];
                                // SAFETY: AVX-512 VNNI and `all_q8` verified; `r0 + i + 3 < m.out_dim`.
                                unsafe {
                                    dot_q4_g64_vnni_4rows(
                                        q4_view(m),
                                        r0 + i,
                                        q8_view(xs[j].as_ref()),
                                        &mut tmp4,
                                    )
                                };
                                for (k, &v) in tmp4.iter().enumerate() {
                                    write_out(j, r0 + i + k, v);
                                }
                                j += 1;
                            }
                            i += 4;
                        }
                    } else if avx2 {
                        if m.tiled_4row && (r0 & 3) == 0 {
                            let full_rows = m.out_dim & !3;
                            while i + 4 <= rows_in_chunk && r0 + i + 3 < full_rows {
                                let mut j = 0usize;
                                while j + 2 <= t {
                                    let mut tmp4x2 = [[0.0f32; 2]; 4];
                                    // SAFETY: AVX2+FMA, `all_q8`, `m.tiled_4row`, alignment verified.
                                    unsafe {
                                        dot_q4_g64_avx2_4x2_tiled(
                                            q4_view(m),
                                            r0 + i,
                                            q8_view(xs[j].as_ref()),
                                            q8_view(xs[j + 1].as_ref()),
                                            &mut tmp4x2,
                                        )
                                    };
                                    for (k, row_vals) in tmp4x2.iter().enumerate() {
                                        write_out(j, r0 + i + k, row_vals[0]);
                                        write_out(j + 1, r0 + i + k, row_vals[1]);
                                    }
                                    j += 2;
                                }
                                if j < t {
                                    let mut tmp4 = [0.0f32; 4];
                                    // SAFETY: AVX2+FMA, `all_q8`, `r0 + i + 3 < m.out_dim` verified.
                                    unsafe {
                                        dot_q4_g64_avx2_4rows(
                                            q4_view(m),
                                            r0 + i,
                                            q8_view(xs[j].as_ref()),
                                            &mut tmp4,
                                        )
                                    };
                                    for (k, &v) in tmp4.iter().enumerate() {
                                        write_out(j, r0 + i + k, v);
                                    }
                                }
                                i += 4;
                            }
                        }
                        while i + 2 <= rows_in_chunk && r0 + i + 1 < m.out_dim {
                            let mut j = 0usize;
                            while j + 2 <= t {
                                let mut tmp2x2 = [[0.0f32; 2]; 2];
                                // SAFETY: AVX2+FMA and `all_q8` verified; `r0 + i + 1 < m.out_dim`, `j + 1 < t`.
                                unsafe {
                                    dot_q4_g64_avx2_2x2(
                                        q4_view(m),
                                        r0 + i,
                                        q8_view(xs[j].as_ref()),
                                        q8_view(xs[j + 1].as_ref()),
                                        &mut tmp2x2,
                                    )
                                };
                                write_out(j, r0 + i, tmp2x2[0][0]);
                                write_out(j + 1, r0 + i, tmp2x2[0][1]);
                                write_out(j, r0 + i + 1, tmp2x2[1][0]);
                                write_out(j + 1, r0 + i + 1, tmp2x2[1][1]);
                                j += 2;
                            }
                            if j < t {
                                write_out(j, r0 + i, self.dot_row(r0 + i, xs[j].as_ref()));
                                write_out(j, r0 + i + 1, self.dot_row(r0 + i + 1, xs[j].as_ref()));
                            }
                            i += 2;
                        }
                    }
                }

                if let Self::Bf16 {
                    data,
                    in_dim,
                    out_dim,
                    ..
                } = self
                {
                    let stride_ok = data.len() >= out_dim.saturating_mul(*in_dim).saturating_mul(2);
                    if stride_ok {
                        // L1-optimal K-panel blocking: 4 rows * 1024 * 2 B = 8 KiB BF16 panel
                        // stays hot in 32 KiB L1d while cutting hsum() reductions by 4x vs KC=256.
                        const BF16_KC: usize = 1024;
                        const BF16_MC: usize = 64;
                        #[cfg(target_arch = "x86_64")]
                        let use_4x4 = has_avx512f();
                        #[cfg(target_arch = "aarch64")]
                        let use_4x4 = has_aarch64_neon();
                        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                        let use_4x4 = false;
                        #[cfg(target_arch = "x86_64")]
                        let use_4x3 = !use_4x4 && has_avx2_fma();
                        #[cfg(not(target_arch = "x86_64"))]
                        let use_4x3 = false;

                        while i + 4 <= rows_in_chunk && r0 + i + 3 < *out_dim {
                            let mut j0 = 0usize;
                            while j0 < t {
                                let tile_t = (t - j0).min(BF16_MC);
                                let mut tile = [[0.0f32; BF16_MC]; 4];
                                let mut k0 = 0usize;
                                while k0 < *in_dim {
                                    let k1 = (k0 + BF16_KC).min(*in_dim);
                                    let mut jj = 0usize;
                                    if use_4x4 {
                                        while jj + 4 <= tile_t {
                                            let mut acc = [[0.0f32; 4]; 4];
                                            crate::dot_bf16_4x4_kslice(
                                                data,
                                                r0 + i,
                                                *in_dim,
                                                k0,
                                                k1,
                                                [
                                                    xs[j0 + jj].as_ref().x,
                                                    xs[j0 + jj + 1].as_ref().x,
                                                    xs[j0 + jj + 2].as_ref().x,
                                                    xs[j0 + jj + 3].as_ref().x,
                                                ],
                                                &mut acc,
                                            );
                                            for r in 0..4 {
                                                for c in 0..4 {
                                                    tile[r][jj + c] += acc[r][c];
                                                }
                                            }
                                            jj += 4;
                                        }
                                    } else if use_4x3 {
                                        while jj + 3 <= tile_t {
                                            let mut acc = [[0.0f32; 3]; 4];
                                            crate::dot_bf16_4x3_kslice(
                                                data,
                                                r0 + i,
                                                *in_dim,
                                                k0,
                                                k1,
                                                [
                                                    xs[j0 + jj].as_ref().x,
                                                    xs[j0 + jj + 1].as_ref().x,
                                                    xs[j0 + jj + 2].as_ref().x,
                                                ],
                                                &mut acc,
                                            );
                                            for r in 0..4 {
                                                for c in 0..3 {
                                                    tile[r][jj + c] += acc[r][c];
                                                }
                                            }
                                            jj += 3;
                                        }
                                    }
                                    while jj < tile_t {
                                        let mut acc = [0.0f32; 4];
                                        crate::dot_bf16_4rows_kslice(
                                            data,
                                            r0 + i,
                                            *in_dim,
                                            k0,
                                            k1,
                                            xs[j0 + jj].as_ref().x,
                                            &mut acc,
                                        );
                                        for r in 0..4 {
                                            tile[r][jj] += acc[r];
                                        }
                                        jj += 1;
                                    }
                                    k0 = k1;
                                }
                                for (r, tile_row) in tile.iter().enumerate() {
                                    for (jj, &val) in tile_row.iter().enumerate().take(tile_t) {
                                        write_out(j0 + jj, r0 + i + r, val);
                                    }
                                }
                                j0 += tile_t;
                            }
                            i += 4;
                        }
                    }
                }

                #[cfg(target_arch = "aarch64")]
                if let Self::Q4(m) = self
                    && Self::q4_buffers_valid(m)
                    && aarch64_dotprod
                    && m.tiled_4row
                    && (r0 & 3) == 0
                {
                    let full_rows = m.out_dim & !3;
                    while i + 4 <= rows_in_chunk && r0 + i + 3 < full_rows {
                        let mut j = 0usize;
                        while j + 4 <= t {
                            let mut tmp4x4 = [[0.0f32; 4]; 4];
                            // SAFETY: ARM64 dotprod, `m.tiled_4row`, alignment, and slice lengths verified.
                            unsafe {
                                dot_q4_g64_aarch64_dotprod_4x4_tiled(
                                    q4_view(m),
                                    r0 + i,
                                    [
                                        q8_view(xs[j].as_ref()),
                                        q8_view(xs[j + 1].as_ref()),
                                        q8_view(xs[j + 2].as_ref()),
                                        q8_view(xs[j + 3].as_ref()),
                                    ],
                                    &mut tmp4x4,
                                )
                            };
                            for (k, row_vals) in tmp4x4.iter().enumerate() {
                                for (c, &v) in row_vals.iter().enumerate() {
                                    write_out(j + c, r0 + i + k, v);
                                }
                            }
                            j += 4;
                        }
                        while j < t {
                            let mut tmp4 = [0.0f32; 4];
                            // SAFETY: ARM64 dotprod, `m.tiled_4row`, alignment, and slice lengths verified.
                            unsafe {
                                dot_q4_g64_aarch64_dotprod_4rows_tiled(
                                    q4_view(m),
                                    r0 + i,
                                    q8_view(xs[j].as_ref()),
                                    &mut tmp4,
                                )
                            };
                            for (k, &v) in tmp4.iter().enumerate() {
                                write_out(j, r0 + i + k, v);
                            }
                            j += 1;
                        }
                        i += 4;
                    }
                }

                while i < rows_in_chunk {
                    let r = r0 + i;
                    for (j, x) in xs.iter().enumerate() {
                        write_out(j, r, self.dot_row(r, x.as_ref()));
                    }
                    i += 1;
                }
            });
        });
    }
}

/// A volatile read per 4 KiB visits all pages on the supported hosts, including
/// larger OS pages. These are existing allocations; no request data is saved.
fn touch_slice_pages<T: Copy>(values: &[T]) {
    let element_size = std::mem::size_of::<T>();
    if element_size == 0 || values.is_empty() {
        return;
    }
    let stride = (4096 / element_size).max(1);
    for index in (0..values.len()).step_by(stride) {
        // SAFETY: index is within the initialized slice and T is Copy.
        let value = unsafe { std::ptr::read_volatile(values.as_ptr().add(index)) };
        std::hint::black_box(value);
    }
    // Include a trailing partial page when the allocation is not page aligned.
    // SAFETY: the slice was checked nonempty and the final element is initialized.
    let value = unsafe { std::ptr::read_volatile(values.as_ptr().add(values.len() - 1)) };
    std::hint::black_box(value);
}

#[inline]
pub(crate) fn gelu_tanh(g: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * g * (1.0 + (SQRT_2_OVER_PI * (g + 0.044_715 * g * g * g)).tanh())
}

#[inline]
pub(crate) fn layernorm_inplace(x: &mut [f32], gamma: &[f32], beta: Option<&[f32]>, eps: f32) {
    let n = x.len().max(1) as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps.max(1e-12)).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        let g = gamma.get(i).copied().unwrap_or(1.0);
        let b = beta.and_then(|bb| bb.get(i).copied()).unwrap_or(0.0);
        *v = (*v - mean) * inv * g + b;
    }
}

#[inline]
pub(crate) fn softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}

#[inline]
pub(crate) fn softcap_slice_inplace(xs: &mut [f32], cap: f32) {
    if cap <= 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { softcap_slice_inplace_avx2(xs, cap) };
        return;
    }
    for x in xs.iter_mut() {
        *x = softcap(*x, cap);
    }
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
    pub is_causal: bool,
    pub is_encoder_post_ln: bool,
    pub rope_scaling: RopeScaling,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub norm_topk_prob: bool,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub output_gate_sigmoid: bool,
}

impl CpuModelConfig {
    /// Detects the per-layer tensor prefix across decoder and encoder SafeTensors layouts.
    pub(crate) fn detect_layer_prefix(entries: &[oktin_loader::TensorEntry]) -> &'static str {
        for cand in [
            "model.layers.",
            "encoder.layer.",
            "roberta.encoder.layer.",
            "bert.encoder.layer.",
            "layers.",
        ] {
            if entries.iter().any(|e| e.name.starts_with(cand)) {
                return cand;
            }
        }
        "model.layers."
    }

    /// Derives the model dimensions from SafeTensors / `.oktin` metadata and tensor shapes.
    /// Supports unfused Llama/Qwen2/Qwen3, fused Phi-3/4 (`qkv_proj`/`gate_up_proj`),
    /// Gemma 2/3, sparse MoE (Mixtral / Qwen2-MoE / Qwen3-MoE), and post-LN encoders
    /// (BERT / RoBERTa / XLM-RoBERTa / BGE-M3 / NomicBERT).
    #[cold]
    #[inline(never)]
    pub fn from_loader(loader: &dyn ModelFormatLoader, max_seq: usize) -> Result<Self, String> {
        let meta = loader.metadata();
        let entries = loader.tensor_entries();
        let layer_prefix = Self::detect_layer_prefix(entries);
        let arch_desc =
            oktin_loader::arch::ModelArch::from_model_type(&meta.model_type).descriptor();
        let is_encoder_post_ln =
            arch_desc.arch.is_encoder_only() || layer_prefix.contains("encoder.layer.");
        let is_causal = if is_encoder_post_ln {
            false
        } else {
            meta.is_causal
        };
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
            let expected_qd = nh * hd;
            let gated_qd = (meta
                .linear_attention
                .is_some_and(|config| config.attn_output_gate)
                || meta.output_gate_type.as_deref() == Some("sigmoid"))
            .then(|| expected_qd.saturating_mul(2));
            let q_dim = if gated_qd == Some(qd) {
                expected_qd
            } else {
                qd
            };
            if q_dim != expected_qd {
                return Err(format!(
                    "q_proj row mismatch: got {qd}, expected {expected_qd} ({nh}*{hd}){}",
                    if gated_qd.is_some() {
                        " or fused Q/gate rows"
                    } else {
                        ""
                    }
                ));
            }
            if kvd != nkv * hd {
                return Err(format!(
                    "k_proj row mismatch: got {kvd}, expected {} ({nkv}*{hd})",
                    nkv * hd
                ));
            }
            (q_dim, kvd, nh, nkv, hd)
        } else if let (Some(qd), Some(kvd)) = (
            shape0_opt(&format!("{layer_prefix}0.attention.self.query.weight")),
            shape0_opt(&format!("{layer_prefix}0.attention.self.key.weight")),
        ) {
            let nh = if num_heads_raw > 0 {
                num_heads_raw
            } else {
                (qd / 64).max(1)
            };
            let hd = meta.head_dim.unwrap_or((qd / nh).max(1));
            let nkv = if num_kv_heads_raw > 0 {
                num_kv_heads_raw
            } else {
                (kvd / hd).max(1)
            };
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
        } else if entries
            .iter()
            .any(|e| e.name == format!("{layer_prefix}0.linear_attn.in_proj_qkv.weight"))
        {
            let q_entry = entries.iter().find(|e| {
                e.name.starts_with(layer_prefix) && e.name.ends_with(".self_attn.q_proj.weight")
            });
            let k_entry = entries.iter().find(|e| {
                e.name.starts_with(layer_prefix) && e.name.ends_with(".self_attn.k_proj.weight")
            });
            let nh = num_heads_raw.max(1);
            let nkv = if num_kv_heads_raw > 0 {
                num_kv_heads_raw
            } else {
                nh
            };
            let hd = meta.head_dim.unwrap_or_else(|| (hidden / nh).max(1));
            let qd = q_entry
                .and_then(|e| e.shape.first().copied())
                .unwrap_or(nh * hd);
            let kvd = k_entry
                .and_then(|e| e.shape.first().copied())
                .unwrap_or(nkv * hd);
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
        } else if let Some(id) = shape0_opt(&format!("{layer_prefix}0.intermediate.dense.weight")) {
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
        } else if let Some(e) = entries.iter().find(|e| {
            e.name == format!("{layer_prefix}0.mlp.experts.gate_up_proj") && e.shape.len() == 3
        }) {
            let two_id = e.shape[1];
            if !two_id.is_multiple_of(2) || two_id == 0 {
                return Err(format!("fused 3D gate_up_proj has invalid dim1: {two_id}"));
            }
            (two_id / 2, true)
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
            is_causal,
            is_encoder_post_ln,
            rope_scaling: RopeScaling::None,
            hc_count: meta.hc_count,
            hc_lowrank: meta.hc_lowrank,
            norm_topk_prob: meta.norm_topk_prob,
            indexer_budget: meta.indexer_budget,
            indexer_compress_ratio: meta.indexer_compress_ratio,
            output_gate_sigmoid: meta.output_gate_type.as_deref() == Some("sigmoid"),
        })
    }
}

/// RoPE frequency scaling mode supporting IEEE `f64` angle accumulation (`P-035`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RopeScaling {
    #[default]
    None,
    Linear {
        factor: f64,
    },
    Yarn {
        factor: f64,
        alpha: f64,
        beta: f64,
        attn_factor: f64,
    },
}

/// Pre-computed rotate-half RoPE frequencies with IEEE `f64` angle accumulation.
/// Supports partial rotary embeddings (`rotary_dim < head_dim`, e.g. Phi-4-mini `0.75 * 128 = 96`).
pub struct Rope {
    inv_freq: Vec<f64>,
    head_dim: usize,
    rotary_dim: usize,
    attn_factor: f64,
}

impl Rope {
    pub fn new(head_dim: usize, theta: f32) -> Self {
        Self::new_partial(head_dim, head_dim, theta)
    }

    pub fn new_partial(head_dim: usize, rotary_dim: usize, theta: f32) -> Self {
        Self::new_with_scaling(head_dim, rotary_dim, theta, RopeScaling::None)
    }

    #[cold]
    #[inline(never)]
    pub fn new_with_scaling(
        head_dim: usize,
        rotary_dim: usize,
        theta: f32,
        scaling: RopeScaling,
    ) -> Self {
        let r_dim = (rotary_dim.min(head_dim) & !1).max(2).min(head_dim);
        let half = r_dim / 2;
        let theta_f64 = theta as f64;
        let mut attn_factor = 1.0f64;
        let inv_freq = (0..half)
            .map(|i| {
                let base = 1.0f64 / theta_f64.powf((2.0 * i as f64) / r_dim as f64);
                match scaling {
                    RopeScaling::None => base,
                    RopeScaling::Linear { factor } => base / factor.max(1.0),
                    RopeScaling::Yarn {
                        factor,
                        alpha,
                        beta,
                        attn_factor: af,
                    } => {
                        attn_factor = af;
                        let s = factor.max(1.0);
                        // Linear ramp gamma(r) in [0, 1] over index coordinate r in [0, half].
                        let gamma = if beta > alpha {
                            ((i as f64 - alpha) / (beta - alpha)).clamp(0.0, 1.0)
                        } else if (i as f64) < alpha {
                            0.0
                        } else {
                            1.0
                        };
                        (1.0 - gamma) * (base / s) + gamma * base
                    }
                }
            })
            .collect();
        Self {
            inv_freq,
            head_dim,
            rotary_dim: r_dim,
            attn_factor,
        }
    }

    #[inline]
    pub fn compute_sc(&self, pos: usize, out: &mut [(f32, f32)]) {
        let half = self.rotary_dim / 2;
        let pos_f64 = pos as f64;
        let af = self.attn_factor;
        for (dst, &f) in out.iter_mut().zip(self.inv_freq.iter().take(half)) {
            let (s, c) = (pos_f64 * f).sin_cos();
            *dst = ((s * af) as f32, (c * af) as f32);
        }
    }

    #[inline]
    fn apply_precomputed(&self, heads: &mut [f32], sc: &[(f32, f32)]) {
        let half = self.rotary_dim / 2;
        for head in heads.chunks_exact_mut(self.head_dim) {
            for (i, &(s, c)) in sc.iter().take(half).enumerate() {
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x1 * c + x0 * s;
            }
        }
    }

    /// Applies partial RoPE on the first `rotary_dim` lanes of a single head vector at `pos`.
    #[inline]
    pub fn apply_partial(&self, head: &mut [f32], pos: usize, rotary_dim: usize) {
        let half = rotary_dim.min(self.rotary_dim).min(head.len()) / 2;
        if half == 0 {
            return;
        }
        let pos_f64 = pos as f64;
        let af = self.attn_factor;
        for (i, &f) in self.inv_freq.iter().take(half).enumerate() {
            let (s, c) = (pos_f64 * f).sin_cos();
            let (sf, cf) = ((s * af) as f32, (c * af) as f32);
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cf - x1 * sf;
            head[i + half] = x1 * cf + x0 * sf;
        }
    }
}

pub(crate) fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    rmsnorm_into(x, w, eps, &mut out);
    out
}

#[inline]
fn rmsnorm_inv(x: &[f32], eps: f32) -> f32 {
    let sum_sq = {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma() {
                unsafe { sum_sq_f64_avx2(x) }
            } else {
                x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
        }
    };
    let mean_sq = sum_sq / (x.len().max(1) as f64);
    (1.0 / (mean_sq + eps as f64).sqrt()) as f32
}

#[inline]
pub(crate) fn rmsnorm_scale_slice(x: &[f32], w: &[f32], inv: f32, dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 availability verified at runtime.
        unsafe { rmsnorm_scale_avx2(x, w, inv, dst) };
        return;
    }
    for ((d, &a), &b) in dst.iter_mut().zip(x).zip(w) {
        *d = a * inv * b;
    }
}

pub(crate) fn rmsnorm_into(x: &[f32], w: &[f32], eps: f32, dst: &mut Vec<f32>) {
    let inv = rmsnorm_inv(x, eps);
    dst.resize(x.len(), 0.0);
    rmsnorm_scale_slice(x, w, inv, dst);
}

pub(crate) fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let inv = rmsnorm_inv(x, eps);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 availability verified at runtime.
        unsafe { rmsnorm_scale_inplace_avx2(x, w, inv) };
        return;
    }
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

impl CpuMoeExpert {
    fn memory_bytes(&self) -> usize {
        self.gate_w
            .memory_bytes()
            .saturating_add(self.up_w.memory_bytes())
            .saturating_add(self.down_w.memory_bytes())
    }

    fn touch_pages(&self) {
        self.gate_w.touch_pages();
        self.up_w.touch_pages();
        self.down_w.touch_pages();
    }
}

/// Sigmoid-gated shared expert MLP (`Qwen4MoeTextSparseMoeBlock.shared_expert`).
pub struct CpuSharedExpert {
    pub gate_w: HostWeight,
    pub up_w: HostWeight,
    pub down_w: HostWeight,
    pub gate_router: Vec<f32>,
}

impl CpuSharedExpert {
    pub fn memory_bytes(&self) -> usize {
        self.gate_w.memory_bytes()
            + self.up_w.memory_bytes()
            + self.down_w.memory_bytes()
            + self.gate_router.len() * 4
    }

    pub fn forward_token(
        &self,
        x_prep: &PreparedInput,
        x: &[f32],
        use_gelu_tanh: bool,
    ) -> Vec<f32> {
        let id = self.gate_w.out_dim();
        let hidden = self.down_w.out_dim();
        let mut gate = vec![0.0f32; id];
        let mut up = vec![0.0f32; id];
        self.gate_w.matmul(std::slice::from_ref(x_prep), &mut gate);
        self.up_w.matmul(std::slice::from_ref(x_prep), &mut up);
        let act_vec = swiglu_activate_vec(&gate, &up, use_gelu_tanh);
        let act_prep = PreparedInput::new_for(act_vec, self.down_w.needs_q4_prep());
        let mut s_out = vec![0.0f32; hidden];
        self.down_w.matmul(&[act_prep], &mut s_out);
        let gate_logit: f32 = self.gate_router.iter().zip(x).map(|(&a, &b)| a * b).sum();
        let gate_scale = 1.0f32 / (1.0 + (-gate_logit).exp());
        for v in &mut s_out {
            *v *= gate_scale;
        }
        s_out
    }
}

#[inline(never)]
fn swiglu_activate_vec(gate: &[f32], up: &[f32], use_gelu_tanh: bool) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let a = if use_gelu_tanh {
                gelu_tanh(g)
            } else {
                g / (1.0 + (-g).exp())
            };
            a * u
        })
        .collect()
}

/// Sparse MoE router + experts block (Mixtral / Qwen2-MoE / Qwen3-MoE / Qwen4-MoE).
pub struct CpuMoeBlock {
    pub router: Vec<f32>,
    pub num_experts: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub experts: Vec<CpuMoeExpert>,
    /// Flattened 3D fused `gate_up_proj` (`[num_experts * 2 * inter_dim, hidden]`) for Qwen4-MoE.
    pub fused_gate_up: Option<HostWeight>,
    /// Flattened 3D fused `down_proj` (`[num_experts * hidden, inter_dim]`) for Qwen4-MoE.
    pub fused_down: Option<HostWeight>,
    /// Per-expert intermediate dimension when using `fused_gate_up` / `fused_down`.
    pub inter_dim: usize,
    /// Optional sigmoid-gated shared expert (Qwen4-MoE).
    pub shared_expert: Option<CpuSharedExpert>,
}

impl CpuMoeBlock {
    pub fn memory_bytes(&self) -> usize {
        self.router.len() * 4
            + self
                .experts
                .iter()
                .map(|e| e.gate_w.memory_bytes() + e.up_w.memory_bytes() + e.down_w.memory_bytes())
                .sum::<usize>()
            + self
                .fused_gate_up
                .as_ref()
                .map_or(0, HostWeight::memory_bytes)
            + self.fused_down.as_ref().map_or(0, HostWeight::memory_bytes)
            + self
                .shared_expert
                .as_ref()
                .map_or(0, CpuSharedExpert::memory_bytes)
    }

    /// Returns per-expert memory footprint for cache telemetry (handles both 2D and 3D fused layouts).
    pub fn expert_memory_bytes(&self, expert_id: usize) -> usize {
        if let Some(ex) = self.experts.get(expert_id) {
            return ex.memory_bytes();
        }
        if let (Some(gu), Some(dn)) = (&self.fused_gate_up, &self.fused_down) {
            return (gu.memory_bytes() + dn.memory_bytes())
                .checked_div(self.num_experts.max(1))
                .unwrap_or(1)
                .max(1);
        }
        1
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
        if let (Some(fused_gu), Some(fused_dn)) = (&self.fused_gate_up, &self.fused_down) {
            let id = self.inter_dim;
            let mut gate_up = vec![0.0f32; 2 * id];
            let mut e_out = vec![0.0f32; self.hidden];
            for &(expert_id, weight) in &probs {
                fused_gu.matmul_single_rows(expert_id * 2 * id, x_prep.as_ref(), &mut gate_up);
                let (gate, up) = gate_up.split_at(id);
                let act_vec = swiglu_activate_vec(gate, up, use_gelu_tanh);
                let act_prep = PreparedInput::new_for(act_vec, fused_dn.needs_q4_prep());
                fused_dn.matmul_single_rows(expert_id * self.hidden, act_prep.as_ref(), &mut e_out);
                for (o, &v) in out.iter_mut().zip(&e_out) {
                    *o += weight * v;
                }
            }
        } else {
            for &(expert_id, weight) in &probs {
                let ex = &self.experts[expert_id];
                let id = ex.gate_w.out_dim();
                let mut gate = vec![0.0f32; id];
                let mut up = vec![0.0f32; id];
                ex.gate_w.matmul(std::slice::from_ref(&x_prep), &mut gate);
                ex.up_w.matmul(std::slice::from_ref(&x_prep), &mut up);
                let act_vec = swiglu_activate_vec(&gate, &up, use_gelu_tanh);
                let act_prep = PreparedInput::new_for(act_vec, ex.down_w.needs_q4_prep());
                let mut e_out = vec![0.0f32; self.hidden];
                ex.down_w.matmul(&[act_prep], &mut e_out);
                for (o, &v) in out.iter_mut().zip(&e_out) {
                    *o += weight * v;
                }
            }
        }
        if let Some(ref shared) = self.shared_expert {
            let s_out = shared.forward_token(&x_prep, x, use_gelu_tanh);
            for (o, &v) in out.iter_mut().zip(&s_out) {
                *o += v;
            }
        }
        (out, probs)
    }
}

/// QSA Sparse Attention Indexer weights (`Qwen4MoeTextQSAIndexer`).
pub struct QsaIndexerWeights {
    pub index_qk_proj: HostWeight,
    pub q_layernorm: Vec<f32>,
    pub k_layernorm: Vec<f32>,
    pub n_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub budget: usize,
    pub compress_ratio: usize,
}

/// Rolling compressed K-cache and incomplete group tail for `Qwen4MoeTextQSAIndexer`.
#[derive(Clone, Debug, Default)]
pub struct QsaIndexerState {
    /// Compressed K blocks `[num_blocks * head_dim]`.
    pub compressed_k: Vec<f32>,
    /// Rolling incomplete group K vectors `[tail_len * head_dim]`.
    pub tail_k: Vec<f32>,
    /// Token positions for each entry in `tail_k`.
    pub tail_pos: Vec<usize>,
    /// Total tokens ingested into this indexer state.
    pub total_tokens: usize,
}

impl QsaIndexerState {
    pub fn clear_zeroize(&mut self) {
        oktin_protocol::zeroize_f32(&mut self.compressed_k);
        oktin_protocol::zeroize_f32(&mut self.tail_k);
        self.compressed_k.clear();
        self.tail_k.clear();
        self.tail_pos.clear();
        self.total_tokens = 0;
    }
}

impl QsaIndexerWeights {
    pub fn memory_bytes(&self) -> usize {
        self.index_qk_proj.memory_bytes() + (self.q_layernorm.len() + self.k_layernorm.len()) * 4
    }

    /// Processes one token at `pos`, updates the compressed K-cache, and returns either:
    /// - `None` when `total_tokens <= budget` (dense causal attention over `0..=pos`), or
    /// - `Some(positions)` containing the sorted causal token positions selected by top-block scoring.
    #[inline(never)]
    pub fn step_and_select(
        &self,
        state: &mut QsaIndexerState,
        x_tok: &[f32],
        pos: usize,
        rope: &Rope,
        rotary_dim: usize,
        eps: f32,
    ) -> Option<Vec<usize>> {
        debug_assert_eq!(self.kv_heads, 1, "QsaIndexerWeights expects kv_heads == 1");
        let hd = self.head_dim;
        let q_len = self.n_heads * hd;
        let k_len = self.kv_heads * hd;
        let x_prep = PreparedInput::new_for(x_tok.to_vec(), self.index_qk_proj.needs_q4_prep());
        let mut qk = vec![0.0f32; q_len + k_len];
        self.index_qk_proj.matmul(&[x_prep], &mut qk);
        let (q_raw, k_raw) = qk.split_at(q_len);

        let rdim = rotary_dim.min(hd);
        let mut q_normed = vec![0.0f32; q_len];
        for h in 0..self.n_heads {
            let off = h * hd;
            oktin_kernels_cpu::elem::rmsnorm_unit_offset_f32(
                &mut q_normed[off..off + hd],
                &q_raw[off..off + hd],
                &self.q_layernorm,
                eps,
            );
            rope.apply_partial(&mut q_normed[off..off + hd], pos, rdim);
        }

        // Accumulate K into the current compression group of size `compress_ratio`.
        let cr = self.compress_ratio.max(1);
        state.tail_k.extend_from_slice(&k_raw[..hd]);
        state.tail_pos.push(pos);
        state.total_tokens += 1;

        if state.tail_pos.len() == cr {
            let mut k_mean = vec![0.0f32; hd];
            let inv_cr = 1.0f32 / (cr as f32);
            for g in 0..cr {
                let row = &state.tail_k[g * hd..(g + 1) * hd];
                for d in 0..hd {
                    k_mean[d] += row[d];
                }
            }
            for v in &mut k_mean {
                *v *= inv_cr;
            }
            let mut k_comp = vec![0.0f32; hd];
            oktin_kernels_cpu::elem::rmsnorm_unit_offset_f32(
                &mut k_comp,
                &k_mean,
                &self.k_layernorm,
                eps,
            );
            // Upstream rotates the compressed block with the first token's RoPE position.
            rope.apply_partial(&mut k_comp, state.tail_pos[0], rdim);
            state.compressed_k.extend_from_slice(&k_comp);
            state.tail_k.clear();
            state.tail_pos.clear();
        }

        if self.budget == 0 || state.total_tokens <= self.budget {
            return None;
        }

        let num_blocks = state.compressed_k.len() / hd;
        let top_blocks = (self.budget / cr).max(1).min(num_blocks);
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let mut block_scores: Vec<(usize, f32)> = (0..num_blocks)
            .map(|blk| {
                let kb = &state.compressed_k[blk * hd..(blk + 1) * hd];
                let mut sum = 0.0f32;
                for h in 0..self.n_heads {
                    let qh = &q_normed[h * hd..(h + 1) * hd];
                    let dot: f32 = qh.iter().zip(kb).map(|(&a, &b)| a * b).sum();
                    if dot > 0.0 {
                        sum += dot;
                    }
                }
                (blk, sum * inv_sqrt_hd)
            })
            .collect();
        block_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        block_scores.truncate(top_blocks);

        let mut selected = Vec::with_capacity(top_blocks * cr + state.tail_pos.len());
        for (blk, _) in block_scores {
            let start = blk * cr;
            let end = (start + cr).min(pos + 1);
            for p in start..end {
                selected.push(p);
            }
        }
        // Always include the current partial tail tokens (up to `pos`).
        for &tp in &state.tail_pos {
            if tp <= pos {
                selected.push(tp);
            }
        }
        selected.sort_unstable();
        selected.dedup();
        Some(selected)
    }
}

/// CPU Gated DeltaNet (`Qwen3.5` / SSM) linear-attention layer with constant `O(1)` state.
pub struct CpuLinearAttn {
    pub in_proj_qkv: HostWeight,
    pub in_proj_a: Option<HostWeight>,
    pub in_proj_b: Option<HostWeight>,
    pub conv1d_w: Vec<f32>,
    pub conv1d_b: Option<Vec<f32>>,
    pub out_proj: HostWeight,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub state: crate::linear_attn::GatedDeltaNetState,
    pub snapshot: Option<crate::linear_attn::GatedDeltaNetState>,
    pub gdn_radix: oktin_kv::radix::RadixPrefixTree,
    pub allow_prefix_cache: bool,
}

impl CpuLinearAttn {
    pub fn memory_bytes(&self) -> usize {
        self.in_proj_qkv.memory_bytes()
            + self.in_proj_a.as_ref().map_or(0, HostWeight::memory_bytes)
            + self.in_proj_b.as_ref().map_or(0, HostWeight::memory_bytes)
            + self.out_proj.memory_bytes()
            + (self.conv1d_w.len()
                + self.conv1d_b.as_ref().map_or(0, Vec::len)
                + self.a_log.len()
                + self.dt_bias.len())
                * 4
            + self.state.memory_bytes()
            + self
                .snapshot
                .as_ref()
                .map_or(0, crate::linear_attn::GatedDeltaNetState::memory_bytes)
    }

    pub fn save_snapshot(&mut self) {
        self.snapshot = Some(self.state.clone());
    }

    pub fn restore_snapshot(&mut self) -> bool {
        if let Some(ref snap) = self.snapshot {
            self.state = snap.clone();
            true
        } else {
            false
        }
    }

    /// Restores a block-aligned GDN checkpoint from `gdn_radix` when prefix caching is permitted.
    /// Always returns `false` under `ZdrMode::Strict` (`allow_prefix_cache == false`).
    pub fn restore_gdn_checkpoint(&mut self, node_id: usize, allow_prefix_cache: bool) -> bool {
        if !allow_prefix_cache || !self.allow_prefix_cache {
            return false;
        }
        let Some(bytes) = self.gdn_radix.get_gdn_checkpoint(node_id, true) else {
            return false;
        };
        self.state.restore_from_bytes(bytes).is_ok()
    }

    pub fn clear(&mut self) {
        self.state.clear();
        if let Some(ref mut snap) = self.snapshot {
            snap.clear();
        }
        self.snapshot = None;
        self.gdn_radix.invalidate_all();
    }

    pub fn forward_tokens_residual(
        &mut self,
        normed: &[f32],
        hidden: &mut [f32],
        t: usize,
        hidden_dim: usize,
        zdr_strict: bool,
    ) {
        let cfg = self.state.cfg;
        let qkv_dim = cfg.qkv_dim();
        let conv_dim = cfg.conv_dim();
        let nh = cfg.num_heads;
        let mut qkv = vec![0.0f32; conv_dim];
        let mut conv_out = vec![0.0f32; conv_dim];
        let mut attn_out = vec![0.0f32; qkv_dim];
        let mut proj = vec![0.0f32; hidden_dim];
        let mut a_raw = vec![0.0f32; nh];
        let mut b_raw = vec![0.0f32; nh];
        let need_qkv_prep = self.in_proj_qkv.needs_q4_prep();
        let need_a_prep = self
            .in_proj_a
            .as_ref()
            .is_some_and(HostWeight::needs_q4_prep);
        let need_b_prep = self
            .in_proj_b
            .as_ref()
            .is_some_and(HostWeight::needs_q4_prep);
        let need_o_prep = self.out_proj.needs_q4_prep();
        let mut q_seq = Vec::with_capacity(t * qkv_dim);
        let mut k_seq = Vec::with_capacity(t * qkv_dim);
        let mut v_seq = Vec::with_capacity(t * qkv_dim);
        let mut a_seq = Vec::with_capacity(t * nh);
        let mut b_seq = Vec::with_capacity(t * nh);
        for j in 0..t {
            let n_row = &normed[j * hidden_dim..(j + 1) * hidden_dim];
            let inp = [PreparedInput::new_for(n_row.to_vec(), need_qkv_prep)];
            self.in_proj_qkv.matmul(&inp, &mut qkv);
            if let Some(ref wa) = self.in_proj_a {
                if need_a_prep == need_qkv_prep {
                    wa.matmul(&inp, &mut a_raw);
                } else {
                    let a_inp = [PreparedInput::new_for(n_row.to_vec(), need_a_prep)];
                    wa.matmul(&a_inp, &mut a_raw);
                }
            }
            if let Some(ref wb) = self.in_proj_b {
                if need_b_prep == need_qkv_prep {
                    wb.matmul(&inp, &mut b_raw);
                } else {
                    let b_inp = [PreparedInput::new_for(n_row.to_vec(), need_b_prep)];
                    wb.matmul(&b_inp, &mut b_raw);
                }
            }
            crate::linear_attn::causal_conv1d_silu_step(
                &qkv,
                &mut self.state.conv_state,
                &self.conv1d_w,
                self.conv1d_b.as_deref(),
                conv_dim,
                cfg.conv_kernel,
                &mut conv_out,
            );
            q_seq.extend_from_slice(&conv_out[..qkv_dim]);
            k_seq.extend_from_slice(&conv_out[qkv_dim..2 * qkv_dim]);
            v_seq.extend_from_slice(&conv_out[2 * qkv_dim..3 * qkv_dim]);
            a_seq.extend_from_slice(&a_raw);
            b_seq.extend_from_slice(&b_raw);
        }
        let mut attn_seq = vec![0.0f32; t * qkv_dim];
        let allow_ckpt = !zdr_strict && self.allow_prefix_cache;
        let radix = &mut self.gdn_radix;
        crate::linear_attn::deltanet_prefill_with_checkpoints(
            &mut self.state,
            &q_seq,
            &k_seq,
            &v_seq,
            &a_seq,
            &b_seq,
            &self.a_log,
            &self.dt_bias,
            t,
            allow_ckpt,
            &mut attn_seq,
            |tok_count, st| {
                let node_id = radix.insert(&[tok_count as u32], tok_count as u64);
                let _ = radix.insert_gdn_checkpoint(node_id, st.snapshot_bytes(), true);
            },
        );
        for j in 0..t {
            let attn_row = &attn_seq[j * qkv_dim..(j + 1) * qkv_dim];
            attn_out.copy_from_slice(attn_row);
            let o_inp = [PreparedInput::new_for(attn_out.clone(), need_o_prep)];
            self.out_proj.matmul(&o_inp, &mut proj);
            let dst_row = &mut hidden[j * hidden_dim..(j + 1) * hidden_dim];
            for (dst, &pv) in dst_row.iter_mut().zip(&proj) {
                *dst += pv;
            }
        }
        if zdr_strict {
            oktin_protocol::zeroize_f32(&mut qkv);
            oktin_protocol::zeroize_f32(&mut conv_out);
            oktin_protocol::zeroize_f32(&mut attn_out);
            oktin_protocol::zeroize_f32(&mut attn_seq);
            oktin_protocol::zeroize_f32(&mut q_seq);
            oktin_protocol::zeroize_f32(&mut k_seq);
            oktin_protocol::zeroize_f32(&mut v_seq);
            oktin_protocol::zeroize_f32(&mut a_seq);
            oktin_protocol::zeroize_f32(&mut b_seq);
            oktin_protocol::zeroize_f32(&mut proj);
            oktin_protocol::zeroize_f32(&mut a_raw);
            oktin_protocol::zeroize_f32(&mut b_raw);
        }
    }
}

/// One transformer decoder or encoder layer resident in RAM, with its own KV cache.
pub struct CpuLayer {
    pub in_norm: Vec<f32>,
    pub in_norm_b: Option<Vec<f32>>,
    pub q_w: HostWeight,
    pub q_b: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_w: HostWeight,
    pub k_b: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub v_w: HostWeight,
    pub v_b: Option<Vec<f32>>,
    pub o_w: HostWeight,
    pub o_b: Option<Vec<f32>>,
    pub post_norm: Vec<f32>,
    pub post_norm_b: Option<Vec<f32>>,
    pub pre_ffn_norm: Option<Vec<f32>>,
    pub post_ffn_norm: Option<Vec<f32>>,
    pub gate_w: HostWeight,
    pub up_w: HostWeight,
    pub up_b: Option<Vec<f32>>,
    pub down_w: HostWeight,
    pub down_b: Option<Vec<f32>>,
    pub has_gate: bool,
    /// Qwen3.5 full attention fuses per-head Q and sigmoid output-gate projections.
    pub attn_output_gate: bool,
    pub moe: Option<CpuMoeBlock>,
    pub linear_attn: Option<CpuLinearAttn>,
    pub attn_hc: Option<crate::hyper_conn::HyperConnWeights>,
    pub mlp_hc: Option<crate::hyper_conn::HyperConnWeights>,
    pub ple: Option<crate::ple::PleLayer>,
    pub qsa_indexer: Option<QsaIndexerWeights>,
    pub qsa_state: Option<QsaIndexerState>,
    kv: HeadMajorKv,
    turbo_seed: u64,
    turbo_mode: crate::kv_turbo::TurboQuantMode,
    turbo_n_kv: usize,
    turbo_padded_hd: usize,
    zdr_strict: bool,
    k_turbo: Vec<i8>,
    k_turbo_scale: Vec<f32>,
    v_turbo: Vec<i8>,
    v_turbo_scale: Vec<f32>,
    k_turbo_blocks: Vec<crate::kv_turbo::TurboBlock32>,
    v_turbo_blocks: Vec<crate::kv_turbo::TurboBlock32>,
}

/// Per-phase wall-clock timing breakdown for CPU and CUDA model loading.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LoadPhaseTimings {
    pub mmap_read: std::time::Duration,
    pub quantize: std::time::Duration,
    pub h2d_upload: std::time::Duration,
    pub cache_write: std::time::Duration,
    pub cache_hits: usize,
    pub cache_misses: usize,
}

impl LoadPhaseTimings {
    pub fn merge(&mut self, other: &Self) {
        self.mmap_read = self.mmap_read.saturating_add(other.mmap_read);
        self.quantize = self.quantize.saturating_add(other.quantize);
        self.h2d_upload = self.h2d_upload.saturating_add(other.h2d_upload);
        self.cache_write = self.cache_write.saturating_add(other.cache_write);
        self.cache_hits = self.cache_hits.saturating_add(other.cache_hits);
        self.cache_misses = self.cache_misses.saturating_add(other.cache_misses);
    }

    pub fn format_summary(&self, total: std::time::Duration) -> String {
        format!(
            "mmap_read={}ms quantize={}ms h2d_upload={}ms cache_write={}ms total={}ms (cache_hits={} cache_misses={})",
            self.mmap_read.as_millis(),
            self.quantize.as_millis(),
            self.h2d_upload.as_millis(),
            self.cache_write.as_millis(),
            total.as_millis(),
            self.cache_hits,
            self.cache_misses,
        )
    }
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
        cache_writer: Option<&mut dyn oktin_loader::q4_cache::Q4CacheSink>,
    ) -> Result<Self, String> {
        Self::load_with_cache_timings(loader, l, use_q4, q4_cache, cache_writer, None)
    }

    /// Loads layer `l` with an optional `.oktin` Q4 cache reader/writer and phase timing accumulator.
    pub fn load_with_cache_timings(
        loader: &dyn ModelFormatLoader,
        l: usize,
        use_q4: bool,
        q4_cache: Option<&oktin_loader::q4_cache::Q4CacheMmap>,
        cache_writer: Option<&mut dyn oktin_loader::q4_cache::Q4CacheSink>,
        timings: Option<&mut LoadPhaseTimings>,
    ) -> Result<Self, String> {
        let policy = if use_q4 {
            CpuQuantPolicy::Fixed(QuantTier::Q4G64)
        } else {
            CpuQuantPolicy::Bf16
        };
        Self::load_with_policy_and_cache_timings(
            loader,
            l,
            loader.metadata().layer_count as usize,
            policy,
            q4_cache,
            cache_writer,
            timings,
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
        cache_writer: Option<&mut dyn oktin_loader::q4_cache::Q4CacheSink>,
    ) -> Result<Self, String> {
        Self::load_with_policy_and_cache_timings(
            loader,
            l,
            total_layers,
            policy,
            q4_cache,
            cache_writer,
            None,
        )
    }

    /// Loads layer `l` with a full [`CpuQuantPolicy`], optional `.oktin` Q4 cache, and phase timings.
    pub fn load_with_policy_and_cache_timings(
        loader: &dyn ModelFormatLoader,
        l: usize,
        total_layers: usize,
        policy: CpuQuantPolicy,
        q4_cache: Option<&oktin_loader::q4_cache::Q4CacheMmap>,
        mut cache_writer: Option<&mut dyn oktin_loader::q4_cache::Q4CacheSink>,
        mut timings: Option<&mut LoadPhaseTimings>,
    ) -> Result<Self, String> {
        let local_timings = std::cell::RefCell::new(LoadPhaseTimings::default());
        let meta = loader.metadata();
        let arch_desc =
            oktin_loader::arch::ModelArch::from_model_type(&meta.model_type).descriptor();
        let unit_offset = arch_desc.rmsnorm_unit_offset;
        let entries = loader.tensor_entries();
        let layer_prefix = CpuModelConfig::detect_layer_prefix(entries);
        let layer_base = format!("{layer_prefix}{l}.");
        let read = |name: &str| -> Result<&[u8], String> {
            let t0 = std::time::Instant::now();
            let res = loader
                .weights_slice(name)
                .map_err(|e| format!("read {name}: {e}"));
            local_timings.borrow_mut().mmap_read += t0.elapsed();
            res
        };
        let mut weight = |suffix: &str| -> Result<HostWeight, String> {
            let name = format!("{layer_base}{suffix}");
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let tier = policy.resolve_tensor(&name, total_layers);
            let cache_eligible = tier == Some(QuantTier::Q4G64) && e.shape.len() == 2;
            if cache_eligible && let Some(cache) = q4_cache {
                let t_hit = std::time::Instant::now();
                let hit = cache.get(&name).and_then(|(od, id, q4, scales)| {
                    if od == e.shape[0] && id == e.shape[1] {
                        if HostWeight::use_q4_tiled4() {
                            if selected_cpu_tier() == CpuSimdTier::Avx512Vnni16Row && od >= 16 {
                                Q4Matrix::from_raw_bf16_scales_tiled16(q4, scales, od, id)
                            } else {
                                Q4Matrix::from_raw_bf16_scales_tiled4(q4, scales, od, id)
                            }
                        } else {
                            Q4Matrix::from_raw_bf16_scales(q4, scales, od, id)
                        }
                    } else {
                        None
                    }
                });
                let hit_elapsed = t_hit.elapsed();
                if let Some(m) = hit {
                    {
                        let mut lt = local_timings.borrow_mut();
                        lt.mmap_read += hit_elapsed;
                        lt.cache_hits += 1;
                    }
                    cache.advise_dont_need(&name);
                    return Ok(HostWeight::Q4(m));
                }
                let mut lt = local_timings.borrow_mut();
                lt.mmap_read += hit_elapsed;
                lt.cache_misses += 1;
            }
            let bytes = read(&name)?;
            let t_conv = std::time::Instant::now();
            let bf16 = to_bf16_bytes(&name, e.dtype, bytes)?;
            local_timings.borrow_mut().mmap_read += t_conv.elapsed();
            let (out_dim, in_dim) = match e.shape.as_slice() {
                [o, i] => (*o, *i),
                _ => (1, bf16.len() / 2),
            };
            let t_q = std::time::Instant::now();
            let mut w = HostWeight::from_bf16_with_tier(&bf16, out_dim, in_dim, tier)?;
            local_timings.borrow_mut().quantize += t_q.elapsed();
            if let (Some(writer), HostWeight::Q4(m)) = (cache_writer.as_deref_mut(), &w) {
                let t_cw = std::time::Instant::now();
                let scales_bf16 = m.scales_to_bf16_bytes();
                let _ = writer.write_entry(&oktin_loader::q4_cache::Q4CacheEntry {
                    name: &name,
                    out_dim: m.out_dim,
                    in_dim: m.in_dim,
                    q4_data: &m.packed,
                    scales_bf16: &scales_bf16,
                });
                local_timings.borrow_mut().cache_write += t_cw.elapsed();
            }
            w.repack_q4_auto_tiles();
            let _ = loader.advise_tensor(&name, AdviceHint::DontNeed);
            Ok(w)
        };
        let owned_f32 =
            |name: &str, dtype: oktin_loader::TensorDtype| -> Result<Vec<f32>, String> {
                let data = decode_tensor_to_f32(name, dtype, read(name)?)?;
                let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
                Ok(data)
            };
        let vec_opt = |suffix: &str| -> Result<Option<Vec<f32>>, String> {
            let name = format!("{layer_base}{suffix}");
            if let Some(e) = entries.iter().find(|e| e.name == name) {
                Ok(Some(owned_f32(&name, e.dtype)?))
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

        // Post-LN encoder path (BERT / RoBERTa / XLM-RoBERTa / BGE-M3).
        if entries
            .iter()
            .any(|e| e.name == format!("{layer_base}attention.self.query.weight"))
        {
            let dummy_gate = HostWeight::Bf16 {
                data: Vec::new(),
                out_dim: 0,
                in_dim: 0,
            };
            let layer = Self {
                in_norm: norm_req("attention.output.LayerNorm.weight")?,
                in_norm_b: vec_opt("attention.output.LayerNorm.bias")?,
                q_w: weight("attention.self.query.weight")?,
                q_b: vec_opt("attention.self.query.bias")?,
                q_norm: None,
                k_w: weight("attention.self.key.weight")?,
                k_b: vec_opt("attention.self.key.bias")?,
                k_norm: None,
                v_w: weight("attention.self.value.weight")?,
                v_b: vec_opt("attention.self.value.bias")?,
                o_w: weight("attention.output.dense.weight")?,
                o_b: vec_opt("attention.output.dense.bias")?,
                post_norm: norm_req("output.LayerNorm.weight")?,
                post_norm_b: vec_opt("output.LayerNorm.bias")?,
                pre_ffn_norm: None,
                post_ffn_norm: None,
                gate_w: dummy_gate,
                up_w: weight("intermediate.dense.weight")?,
                up_b: vec_opt("intermediate.dense.bias")?,
                down_w: weight("output.dense.weight")?,
                down_b: vec_opt("output.dense.bias")?,
                has_gate: false,
                attn_output_gate: false,
                moe: None,
                linear_attn: None,
                attn_hc: None,
                mlp_hc: None,
                ple: None,
                qsa_indexer: None,
                qsa_state: None,
                kv: HeadMajorKv::default(),
                turbo_seed: 0,
                turbo_mode: crate::kv_turbo::TurboQuantMode::I8,
                turbo_n_kv: 0,
                turbo_padded_hd: 0,
                zdr_strict: false,
                k_turbo: Vec::new(),
                k_turbo_scale: Vec::new(),
                v_turbo: Vec::new(),
                v_turbo_scale: Vec::new(),
                k_turbo_blocks: Vec::new(),
                v_turbo_blocks: Vec::new(),
            };
            if let Some(t) = timings.as_deref_mut() {
                t.merge(&local_timings.into_inner());
            }
            return Ok(layer);
        }

        let has_gdn = entries
            .iter()
            .any(|e| e.name == format!("{layer_base}linear_attn.in_proj_qkv.weight"))
            && entries
                .iter()
                .any(|e| e.name == format!("{layer_base}linear_attn.conv1d.weight"))
            && entries
                .iter()
                .any(|e| e.name == format!("{layer_base}linear_attn.out_proj.weight"));
        let linear_attn = if has_gdn {
            let in_proj_qkv = weight("linear_attn.in_proj_qkv.weight")?;
            let out_proj = weight("linear_attn.out_proj.weight")?;
            let c_name = format!("{layer_base}linear_attn.conv1d.weight");
            let c_entry = entries
                .iter()
                .find(|e| e.name == c_name)
                .ok_or_else(|| format!("missing tensor: {c_name}"))?;
            let conv1d_w = owned_f32(&c_name, c_entry.dtype)?;
            let conv1d_b = vec_opt("linear_attn.conv1d.bias")?;
            let conv_dim = in_proj_qkv.out_dim();
            let conv_kernel = c_entry.shape.last().copied().unwrap_or(0);
            if conv_dim < 3 || !conv_dim.is_multiple_of(3) || conv_kernel == 0 {
                return Err(format!(
                    "invalid GDN conv1d dimensions in {c_name}: conv_dim={conv_dim}, kernel={conv_kernel}"
                ));
            }
            let qkv_dim = conv_dim / 3;
            let head_dim = if let Some(hd) = meta.head_dim
                && hd > 0
                && qkv_dim.is_multiple_of(hd)
            {
                hd
            } else if meta.num_attention_heads > 0
                && qkv_dim.is_multiple_of(meta.num_attention_heads as usize)
            {
                qkv_dim / (meta.num_attention_heads as usize)
            } else {
                out_proj.in_dim().min(qkv_dim)
            };
            if head_dim == 0 || !qkv_dim.is_multiple_of(head_dim) {
                return Err(format!(
                    "invalid GDN head dimensions: qkv_dim={qkv_dim}, head_dim={head_dim}"
                ));
            }
            let num_heads = qkv_dim / head_dim;
            let in_proj_a = if entries
                .iter()
                .any(|e| e.name == format!("{layer_base}linear_attn.in_proj_a.weight"))
            {
                let w = weight("linear_attn.in_proj_a.weight")?;
                if w.out_dim() != num_heads {
                    return Err(format!(
                        "GDN in_proj_a out_dim={} != num_heads={num_heads}",
                        w.out_dim()
                    ));
                }
                Some(w)
            } else {
                None
            };
            let in_proj_b = if entries
                .iter()
                .any(|e| e.name == format!("{layer_base}linear_attn.in_proj_b.weight"))
            {
                let w = weight("linear_attn.in_proj_b.weight")?;
                if w.out_dim() != num_heads {
                    return Err(format!(
                        "GDN in_proj_b out_dim={} != num_heads={num_heads}",
                        w.out_dim()
                    ));
                }
                Some(w)
            } else {
                None
            };
            let conv_w_need = conv_dim
                .checked_mul(conv_kernel)
                .ok_or_else(|| format!("GDN conv1d weight overflow in {c_name}"))?;
            if conv1d_w.len() < conv_w_need {
                return Err(format!("GDN conv1d weight truncated in {c_name}"));
            }
            let a_log = vec_opt("linear_attn.A_log")?.unwrap_or_else(|| vec![0.0; num_heads]);
            let dt_bias = vec_opt("linear_attn.dt_bias")?.unwrap_or_else(|| vec![0.0; num_heads]);
            if a_log.len() < num_heads || dt_bias.len() < num_heads {
                return Err(format!(
                    "GDN A_log/dt_bias shorter than num_heads={num_heads}"
                ));
            }
            Some(CpuLinearAttn {
                in_proj_qkv,
                in_proj_a,
                in_proj_b,
                conv1d_w,
                conv1d_b,
                out_proj,
                a_log,
                dt_bias,
                state: crate::linear_attn::GatedDeltaNetState::new(
                    crate::linear_attn::GatedDeltaNetConfig {
                        num_heads,
                        head_dim,
                        conv_kernel,
                        rms_eps: loader.metadata().rms_norm_eps.max(1e-12),
                    },
                ),
                snapshot: None,
                gdn_radix: oktin_kv::radix::RadixPrefixTree::new(),
                allow_prefix_cache: false,
            })
        } else {
            None
        };
        let empty_w = || HostWeight::Bf16 {
            data: Vec::new(),
            out_dim: 0,
            in_dim: 0,
        };
        let (q_w, q_b, k_w, k_b, v_w, v_b) = if has_gdn {
            (empty_w(), None, empty_w(), None, empty_w(), None)
        } else if entries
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
            let raw = read(&name)?;
            let t_conv = std::time::Instant::now();
            let bf16 = to_bf16_bytes(&name, e.dtype, raw)?;
            local_timings.borrow_mut().mmap_read += t_conv.elapsed();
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
            let row_b = hidden
                .checked_mul(2)
                .ok_or_else(|| "hidden*2 overflow".to_string())?;
            let q_end = qd
                .checked_mul(row_b)
                .ok_or_else(|| "qkv q_end overflow".to_string())?;
            let k_end = qd
                .checked_add(kvd)
                .and_then(|s| s.checked_mul(row_b))
                .ok_or_else(|| "qkv k_end overflow".to_string())?;
            let v_end = qd
                .checked_add(kvd.saturating_mul(2))
                .and_then(|s| s.checked_mul(row_b))
                .ok_or_else(|| "qkv v_end overflow".to_string())?;
            if bf16.len() < v_end {
                return Err(format!(
                    "fused qkv_proj {name} too short: got {} bytes, need {v_end}",
                    bf16.len()
                ));
            }
            let q_slice = &bf16[0..q_end];
            let k_slice = &bf16[q_end..k_end];
            let v_slice = &bf16[k_end..v_end];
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
                let total_b = kvd
                    .checked_mul(2)
                    .and_then(|v| qd.checked_add(v))
                    .ok_or_else(|| "fused qkv_proj.bias size overflow".to_string())?;
                if b.len() < total_b {
                    return Err(format!(
                        "fused qkv_proj.bias too short: got {}, need {total_b}",
                        b.len()
                    ));
                }
                (
                    Some(b[0..qd].to_vec()),
                    Some(b[qd..qd + kvd].to_vec()),
                    Some(b[qd + kvd..total_b].to_vec()),
                )
            } else {
                (None, None, None)
            };
            let t_q = std::time::Instant::now();
            let mut qw = HostWeight::from_bf16_with_tier(q_slice, qd, hidden, q_t)?;
            let mut kw = HostWeight::from_bf16_with_tier(k_slice, kvd, hidden, k_t)?;
            let mut vw = HostWeight::from_bf16_with_tier(v_slice, kvd, hidden, v_t)?;
            qw.repack_q4_auto_tiles();
            kw.repack_q4_auto_tiles();
            vw.repack_q4_auto_tiles();
            local_timings.borrow_mut().quantize += t_q.elapsed();
            let _ = loader.advise_tensor(&name, AdviceHint::DontNeed);
            (qw, qb, kw, kb, vw, vb)
        };

        let attn_output_gate = !has_gdn
            && meta
                .linear_attention
                .is_some_and(|config| config.attn_output_gate);
        if attn_output_gate {
            let head_dim = meta.head_dim.unwrap_or_else(|| {
                (meta.hidden_size as usize / (meta.num_attention_heads as usize).max(1)).max(1)
            });
            let expected = (meta.num_attention_heads as usize)
                .checked_mul(head_dim)
                .and_then(|dim| dim.checked_mul(2))
                .ok_or_else(|| "Qwen3.5 gated q_proj dimension overflow".to_string())?;
            if q_w.out_dim() != expected {
                return Err(format!(
                    "Qwen3.5 attn_output_gate requires fused q_proj out_dim={expected}, got {} in layer {l}",
                    q_w.out_dim()
                ));
            }
        }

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
            let raw = read(&name)?;
            let t_conv = std::time::Instant::now();
            let bf16 = to_bf16_bytes(&name, e.dtype, raw)?;
            local_timings.borrow_mut().mmap_read += t_conv.elapsed();
            let (total_rows, in_dim) = match e.shape.as_slice() {
                [o, i] => (*o, *i),
                _ => return Err(format!("invalid gate_up_proj shape in {name}")),
            };
            let id = total_rows / 2;
            let mid = id
                .checked_mul(in_dim)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| format!("gate_up_proj size overflow in {name}"))?;
            let total_b = mid
                .checked_mul(2)
                .ok_or_else(|| format!("gate_up_proj total overflow in {name}"))?;
            if bf16.len() < total_b {
                return Err(format!(
                    "fused gate_up_proj {name} too short: got {} bytes, need {total_b}",
                    bf16.len()
                ));
            }
            let gt =
                policy.resolve_tensor(&format!("{layer_base}mlp.gate_proj.weight"), total_layers);
            let ut =
                policy.resolve_tensor(&format!("{layer_base}mlp.up_proj.weight"), total_layers);
            let t_q = std::time::Instant::now();
            let mut gw = HostWeight::from_bf16_with_tier(&bf16[..mid], id, in_dim, gt)?;
            let mut uw = HostWeight::from_bf16_with_tier(&bf16[mid..total_b], id, in_dim, ut)?;
            gw.repack_q4_auto_tiles();
            uw.repack_q4_auto_tiles();
            local_timings.borrow_mut().quantize += t_q.elapsed();
            let _ = loader.advise_tensor(&name, AdviceHint::DontNeed);
            (gw, uw, weight("mlp.down_proj.weight")?, None)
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
            let router = owned_f32(&router_name, re.dtype)?;
            let num_experts = re.shape.first().copied().unwrap_or(meta.num_experts);
            let hidden = re
                .shape
                .get(1)
                .copied()
                .unwrap_or(meta.hidden_size as usize);
            let top_k = meta.num_experts_per_tok.max(1);
            let fused_gu_name = format!("{layer_base}mlp.experts.gate_up_proj");
            let fused_dn_name = format!("{layer_base}mlp.experts.down_proj");
            let (experts, fused_gate_up, fused_down, inter_dim) = if let (Some(gue), Some(dne)) = (
                entries
                    .iter()
                    .find(|e| e.name == fused_gu_name && e.shape.len() == 3),
                entries
                    .iter()
                    .find(|e| e.name == fused_dn_name && e.shape.len() == 3),
            ) {
                let id = gue.shape[1] / 2;
                let gu_raw = read(&fused_gu_name)?;
                let gu_bf16 = to_bf16_bytes(&fused_gu_name, gue.dtype, gu_raw)?;
                let dn_raw = read(&fused_dn_name)?;
                let dn_bf16 = to_bf16_bytes(&fused_dn_name, dne.dtype, dn_raw)?;
                let gu_tier = policy.resolve_tensor(&fused_gu_name, total_layers);
                let dn_tier = policy.resolve_tensor(&fused_dn_name, total_layers);
                let mut gu_w = HostWeight::from_bf16_with_tier(
                    &gu_bf16,
                    gue.shape[0] * gue.shape[1],
                    gue.shape[2],
                    gu_tier,
                )?;
                let mut dn_w = HostWeight::from_bf16_with_tier(
                    &dn_bf16,
                    dne.shape[0] * dne.shape[1],
                    dne.shape[2],
                    dn_tier,
                )?;
                gu_w.repack_q4_auto_tiles();
                dn_w.repack_q4_auto_tiles();
                let _ = loader.advise_tensor(&fused_gu_name, AdviceHint::DontNeed);
                let _ = loader.advise_tensor(&fused_dn_name, AdviceHint::DontNeed);
                (Vec::new(), Some(gu_w), Some(dn_w), id)
            } else {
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
                (experts, None, None, 0)
            };
            let shared_expert = if entries
                .iter()
                .any(|e| e.name == format!("{layer_base}mlp.shared_expert.gate_proj.weight"))
            {
                let se_gate_name = format!("{layer_base}mlp.shared_expert_gate.weight");
                let se_gate_e = entries
                    .iter()
                    .find(|e| e.name == se_gate_name)
                    .ok_or_else(|| format!("missing tensor: {se_gate_name}"))?;
                Some(CpuSharedExpert {
                    gate_w: weight("mlp.shared_expert.gate_proj.weight")?,
                    up_w: weight("mlp.shared_expert.up_proj.weight")?,
                    down_w: weight("mlp.shared_expert.down_proj.weight")?,
                    gate_router: owned_f32(&se_gate_name, se_gate_e.dtype)?,
                })
            } else {
                None
            };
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
                    fused_gate_up,
                    fused_down,
                    inter_dim,
                    shared_expert,
                }),
            )
        } else {
            return Err(format!("missing MLP tensors in layer {l}"));
        };

        let mut load_hc =
            |prefix: &str| -> Result<Option<crate::hyper_conn::HyperConnWeights>, String> {
                let norm_sfx = format!("{prefix}.hc_norm.weight");
                // Load raw weights without pre-adding +1.0: HyperConnWeights applies unit-offset RMSNorm.
                let Some(hc_norm) = vec_opt(&norm_sfx)? else {
                    return Ok(None);
                };
                let hidden = meta.hidden_size as usize;
                if hidden == 0 || !hc_norm.len().is_multiple_of(hidden) {
                    return Err(format!(
                        "layer {l}: {prefix}.hc_norm.weight len {} is not divisible by hidden_size {}",
                        hc_norm.len(),
                        hidden
                    ));
                }
                let hc_count = if meta.hc_count > 0 {
                    meta.hc_count
                } else {
                    hc_norm.len() / hidden
                };
                if hc_norm.len() != hc_count.saturating_mul(hidden) {
                    return Err(format!(
                        "layer {l}: {prefix}.hc_norm.weight len {} != hc_count({}) * hidden({})",
                        hc_norm.len(),
                        hc_count,
                        hidden
                    ));
                }
                let mix_down = weight(&format!("{prefix}.input_mix_weight_down.weight"))?;
                let mix_up = weight(&format!("{prefix}.input_mix_weight_up.weight"))?;
                let inj_sfx = format!("{prefix}.block_inject_weight.weight");
                let block_inject = if entries
                    .iter()
                    .any(|e| e.name == format!("{layer_base}{inj_sfx}"))
                {
                    Some(weight(&inj_sfx)?)
                } else {
                    None
                };
                Ok(Some(crate::hyper_conn::HyperConnWeights {
                    hc_count,
                    hidden,
                    hc_norm,
                    mix_down,
                    mix_up,
                    block_inject,
                }))
            };
        let attn_hc = load_hc("attn_hyper_connection")?;
        let mlp_hc = load_hc("mlp_hyper_connection")?;
        let qsa_indexer = if !has_gdn
            && entries
                .iter()
                .any(|e| e.name == format!("{layer_base}self_attn.indexer.index_qk_proj.weight"))
        {
            let index_qk_proj = weight("self_attn.indexer.index_qk_proj.weight")?;
            // Load raw weights without pre-adding +1.0: QsaIndexerWeights applies unit-offset RMSNorm.
            let q_layernorm =
                vec_opt("self_attn.indexer.q_layernorm.weight")?.ok_or_else(|| {
                    format!("missing tensor: {layer_base}self_attn.indexer.q_layernorm.weight")
                })?;
            let k_layernorm =
                vec_opt("self_attn.indexer.k_layernorm.weight")?.ok_or_else(|| {
                    format!("missing tensor: {layer_base}self_attn.indexer.k_layernorm.weight")
                })?;
            let head_dim = if meta.indexer_head_dim > 0 {
                meta.indexer_head_dim
            } else {
                q_layernorm.len()
            };
            let n_heads = if meta.indexer_n_heads > 0 {
                meta.indexer_n_heads
            } else {
                4
            };
            let kv_heads = if meta.indexer_kv_heads > 0 {
                meta.indexer_kv_heads
            } else {
                1
            };
            if kv_heads != 1 {
                return Err(format!(
                    "layer {l}: unsupported indexer_kv_heads={kv_heads} (expected 1)"
                ));
            }
            Some(QsaIndexerWeights {
                index_qk_proj,
                q_layernorm,
                k_layernorm,
                n_heads,
                kv_heads,
                head_dim,
                budget: meta.indexer_budget,
                compress_ratio: meta.indexer_compress_ratio.max(1),
            })
        } else {
            None
        };
        let qsa_state = qsa_indexer.as_ref().map(|_| QsaIndexerState::default());

        let has_ple_weights = entries
            .iter()
            .any(|e| e.name == format!("{layer_base}ple.key_proj.weight"));
        let ple_layer_index = meta.ple_layer_ids.iter().position(|&id| id == l + 1);
        let ple = if has_ple_weights || ple_layer_index.is_some() {
            let ple_idx = ple_layer_index.unwrap_or(0);
            let hidden = meta.hidden_size as usize;
            let hc_count = if meta.hc_count > 0 {
                meta.hc_count
            } else {
                attn_hc.as_ref().map_or(1, |h| h.hc_count)
            };
            let hc_hidden = hc_count.saturating_mul(hidden);
            let ngram_size = if meta.ngram_size > 0 {
                meta.ngram_size
            } else {
                3
            };
            if ngram_size != 3 {
                return Err(format!(
                    "layer {l}: unsupported PLE ngram_size={ngram_size} (expected 3)"
                ));
            }
            let heads_per_ngram = if meta.heads_per_ngram > 0 {
                meta.heads_per_ngram
            } else {
                8
            };
            let conv_kernel_size = if meta.ple_conv_kernel_size > 0 {
                meta.ple_conv_kernel_size
            } else {
                4
            };
            let key_proj = weight("ple.key_proj.weight")?;
            let value_proj = weight("ple.value_proj.weight")?;
            let ple_embed_dim = key_proj.in_dim();
            let norm_key = vec_opt("ple.norm_key.weight")?
                .ok_or_else(|| format!("missing tensor: {layer_base}ple.norm_key.weight"))?;
            let norm_query = vec_opt("ple.norm_query.weight")?
                .ok_or_else(|| format!("missing tensor: {layer_base}ple.norm_query.weight"))?;
            let norm_conv = vec_opt("ple.norm_conv.weight")?
                .ok_or_else(|| format!("missing tensor: {layer_base}ple.norm_conv.weight"))?;
            if hidden == 0
                || hc_hidden == 0
                || norm_key.len() != hc_hidden
                || norm_query.len() != hc_hidden
                || norm_conv.len() != hc_hidden
            {
                return Err(format!(
                    "layer {l}: PLE norm lengths ({}, {}, {}) do not match hc_count({}) * hidden({})",
                    norm_key.len(),
                    norm_query.len(),
                    norm_conv.len(),
                    hc_count,
                    hidden
                ));
            }
            let conv1d_w = vec_opt("ple.conv1d.weight")?
                .ok_or_else(|| format!("missing tensor: {layer_base}ple.conv1d.weight"))?;
            if conv1d_w.len() != hc_hidden.saturating_mul(conv_kernel_size) {
                return Err(format!(
                    "layer {l}: ple.conv1d.weight len {} != hc_hidden({}) * kernel({})",
                    conv1d_w.len(),
                    hc_hidden,
                    conv_kernel_size
                ));
            }
            let load_i64_buf = |sfx: &str| -> Result<Option<Vec<i64>>, String> {
                let full = format!("{layer_base}{sfx}");
                let Some(e) = entries.iter().find(|e| e.name == full) else {
                    return Ok(None);
                };
                if e.dtype != oktin_loader::TensorDtype::I64 {
                    return Err(format!("layer {l}: expected I64 dtype for {full}"));
                }
                let raw = loader.weights_slice(&full).map_err(|err| err.to_string())?;
                if !raw.len().is_multiple_of(8) {
                    return Err(format!("layer {l}: unaligned I64 buffer {full}"));
                }
                Ok(Some(
                    raw.as_chunks::<8>()
                        .0
                        .iter()
                        .map(|&c| i64::from_le_bytes(c))
                        .collect(),
                ))
            };
            let ngram_heads = (ngram_size - 1) * heads_per_ngram;
            let layer_multipliers = load_i64_buf("ple.ple_embedding.layer_multipliers")?
                .unwrap_or_else(|| {
                    crate::ple::build_layer_multipliers(
                        meta.vocab_size as usize,
                        ngram_size,
                        ple_idx,
                        1234,
                    )
                });
            let (default_sizes, default_offsets) =
                crate::ple::build_ngram_head_tables(10_000_000, ple_idx, ngram_heads);
            let head_vocab_sizes =
                load_i64_buf("ple.ple_embedding.ngram_heads_vocab_sizes")?.unwrap_or(default_sizes);
            let head_offsets =
                load_i64_buf("ple.ple_embedding.ngram_heads_offsets")?.unwrap_or(default_offsets);
            let eos = meta.eos_token_id.unwrap_or(248_044);
            Some(crate::ple::PleLayer {
                layer_idx: l,
                hidden,
                hc_count,
                ple_embed_dim,
                ngram_size,
                heads_per_ngram,
                conv_kernel_size,
                conv_dilation: ngram_size,
                layer_multipliers,
                head_vocab_sizes,
                head_offsets,
                key_proj,
                value_proj,
                norm_key,
                norm_query,
                norm_conv,
                conv1d_w,
                state: crate::ple::PleLayerState::new(hc_hidden, conv_kernel_size, ngram_size, eos),
            })
        } else {
            None
        };

        let layer = Self {
            in_norm: if attn_hc.is_some() {
                norm_opt("input_layernorm.weight")?.unwrap_or_default()
            } else {
                norm_req("input_layernorm.weight")?
            },
            in_norm_b: None,
            q_w,
            q_b,
            q_norm: norm_opt("self_attn.q_norm.weight")?,
            k_w,
            k_b,
            k_norm: norm_opt("self_attn.k_norm.weight")?,
            v_w,
            v_b,
            o_w: if has_gdn {
                empty_w()
            } else {
                weight("self_attn.o_proj.weight")?
            },
            o_b: None,
            post_norm: if mlp_hc.is_some() {
                norm_opt("post_attention_layernorm.weight")?.unwrap_or_default()
            } else {
                norm_req("post_attention_layernorm.weight")?
            },
            post_norm_b: None,
            pre_ffn_norm: norm_opt("pre_feedforward_layernorm.weight")?,
            post_ffn_norm: norm_opt("post_feedforward_layernorm.weight")?,
            gate_w,
            up_w,
            up_b: None,
            down_w,
            down_b: None,
            has_gate: true,
            attn_output_gate: attn_output_gate
                || meta.output_gate_type.as_deref() == Some("sigmoid"),
            moe,
            linear_attn,
            attn_hc,
            mlp_hc,
            ple,
            qsa_indexer,
            qsa_state,
            kv: HeadMajorKv::default(),
            turbo_seed: 0,
            turbo_mode: crate::kv_turbo::TurboQuantMode::I8,
            turbo_n_kv: 0,
            turbo_padded_hd: 0,
            zdr_strict: false,
            k_turbo: Vec::new(),
            k_turbo_scale: Vec::new(),
            v_turbo: Vec::new(),
            v_turbo_scale: Vec::new(),
            k_turbo_blocks: Vec::new(),
            v_turbo_blocks: Vec::new(),
        };
        if let Some(t) = timings {
            t.merge(&local_timings.into_inner());
        }
        Ok(layer)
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
            + self
                .attn_hc
                .as_ref()
                .map_or(0, crate::hyper_conn::HyperConnWeights::memory_bytes)
            + self
                .mlp_hc
                .as_ref()
                .map_or(0, crate::hyper_conn::HyperConnWeights::memory_bytes)
            + self
                .ple
                .as_ref()
                .map_or(0, crate::ple::PleLayer::memory_bytes)
            + self
                .qsa_indexer
                .as_ref()
                .map_or(0, QsaIndexerWeights::memory_bytes)
            + self
                .linear_attn
                .as_ref()
                .map_or(0, CpuLinearAttn::memory_bytes)
    }

    pub fn set_zdr_strict(&mut self, strict: bool) {
        self.zdr_strict = strict;
    }

    /// Converts all dense projection matrices in this layer to native BitNet b1.58 ternary format.
    pub fn convert_weights_to_ternary_158(&mut self) {
        self.q_w = self.q_w.to_ternary_158();
        self.k_w = self.k_w.to_ternary_158();
        self.v_w = self.v_w.to_ternary_158();
        self.o_w = self.o_w.to_ternary_158();
        self.gate_w = self.gate_w.to_ternary_158();
        self.up_w = self.up_w.to_ternary_158();
        self.down_w = self.down_w.to_ternary_158();
    }

    pub fn set_turbo_kv(&mut self, enabled: bool, layer_idx: usize) {
        let new_seed = if enabled {
            0x517c_c1b7_2722_0a95u64 ^ (layer_idx as u64)
        } else {
            0
        };
        if self.turbo_seed != new_seed {
            self.clear_and_shrink();
            self.turbo_seed = new_seed;
            self.turbo_n_kv = 0;
            self.turbo_padded_hd = 0;
        }
    }

    pub fn set_turbo_mode(&mut self, mode: crate::kv_turbo::TurboQuantMode, layer_idx: usize) {
        if self.turbo_mode != mode {
            self.clear_and_shrink();
            self.turbo_mode = mode;
        }
        self.set_turbo_kv(true, layer_idx);
    }

    pub fn kv_cache_bytes(&self) -> usize {
        if self.turbo_seed != 0 {
            self.k_turbo.capacity()
                + self.v_turbo.capacity()
                + (self.k_turbo_scale.capacity() + self.v_turbo_scale.capacity()) * 4
                + (self.k_turbo_blocks.capacity() + self.v_turbo_blocks.capacity())
                    * std::mem::size_of::<crate::kv_turbo::TurboBlock32>()
        } else {
            self.kv.bytes()
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.weights_bytes() + self.kv_cache_bytes()
    }

    /// Drops cached positions `>= len` (longest-common-prefix KV reuse).
    /// `_kv_dim` is kept for API compatibility; the head width is stored in the cache itself.
    pub fn truncate(&mut self, len: usize, _kv_dim: usize) {
        if self.zdr_strict {
            for h in self.kv.k.iter_mut().chain(self.kv.v.iter_mut()) {
                let off = len.saturating_mul(self.kv.head_dim);
                if off < h.len() {
                    h[off..].fill(0);
                }
            }
        }
        let prev_len = self
            .kv
            .k
            .first()
            .and_then(|h| h.len().checked_div(self.kv.head_dim))
            .unwrap_or(0);
        self.kv.truncate(len);
        if len == 0 || len < prev_len {
            if let Some(ref mut ple) = self.ple {
                ple.state.clear_zeroize();
            }
            if let Some(ref mut qs) = self.qsa_state {
                qs.clear_zeroize();
            }
        }
        if self.turbo_seed != 0 && self.turbo_n_kv > 0 && self.turbo_padded_hd > 0 {
            self.truncate_turbo(len, self.turbo_n_kv, self.turbo_padded_hd);
        }
    }

    pub fn truncate_turbo(&mut self, len: usize, n_kv: usize, padded_hd: usize) {
        let kv_len = len.saturating_mul(n_kv).saturating_mul(padded_hd);
        let sc_len = len.saturating_mul(n_kv);
        if self.zdr_strict {
            if kv_len < self.k_turbo.len() {
                self.k_turbo[kv_len..].fill(0);
            }
            if kv_len < self.v_turbo.len() {
                self.v_turbo[kv_len..].fill(0);
            }
            if sc_len < self.k_turbo_scale.len() {
                self.k_turbo_scale[sc_len..].fill(0.0);
            }
            if sc_len < self.v_turbo_scale.len() {
                self.v_turbo_scale[sc_len..].fill(0.0);
            }
        }
        self.k_turbo.truncate(kv_len);
        self.v_turbo.truncate(kv_len);
        self.k_turbo_scale.truncate(sc_len);
        self.v_turbo_scale.truncate(sc_len);
        let blk_len = sc_len.saturating_mul(padded_hd / 32);
        self.k_turbo_blocks.truncate(blk_len);
        self.v_turbo_blocks.truncate(blk_len);
    }

    /// Clears every head's positions while preserving the head count.
    pub fn clear(&mut self) {
        if self.zdr_strict {
            for h in self.kv.k.iter_mut().chain(self.kv.v.iter_mut()) {
                h.fill(0);
            }
            self.k_turbo.fill(0);
            self.v_turbo.fill(0);
            self.k_turbo_scale.fill(0.0);
            self.v_turbo_scale.fill(0.0);
            self.k_turbo_blocks
                .fill(crate::kv_turbo::TurboBlock32::default());
            self.v_turbo_blocks
                .fill(crate::kv_turbo::TurboBlock32::default());
        }
        self.kv.clear(false);
        self.k_turbo.clear();
        self.v_turbo.clear();
        self.k_turbo_scale.clear();
        self.v_turbo_scale.clear();
        self.k_turbo_blocks.clear();
        self.v_turbo_blocks.clear();
        if let Some(ref mut gdn) = self.linear_attn {
            gdn.clear();
        }
        if let Some(ref mut ple) = self.ple {
            ple.state.clear_zeroize();
        }
        if let Some(ref mut qsa) = self.qsa_state {
            qsa.clear_zeroize();
        }
    }

    pub fn clear_and_shrink(&mut self) {
        self.clear();
        self.kv.clear(true);
        self.k_turbo.shrink_to_fit();
        self.v_turbo.shrink_to_fit();
        self.k_turbo_scale.shrink_to_fit();
        self.v_turbo_scale.shrink_to_fit();
        self.k_turbo_blocks.shrink_to_fit();
        self.v_turbo_blocks.shrink_to_fit();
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
        self.forward_with_scratch_moe(hidden, start_pos, cfg, rope, scratch, None);
    }

    /// Runs this layer with optional sparse-MoE activation tracking into [`crate::moe_cache::MoeExpertCache`].
    pub fn forward_with_scratch_moe(
        &mut self,
        hidden: &mut [f32],
        start_pos: usize,
        cfg: &CpuModelConfig,
        rope: &Rope,
        scratch: &mut CpuDecodeScratch,
        moe_ctx: Option<(
            &mut crate::moe_cache::MoeExpertCache,
            usize,
            oktin_hw::governor::TrimLevel,
        )>,
    ) {
        self.forward_impl(hidden, start_pos, cfg, rope, scratch, moe_ctx, None)
            .expect("non-paged CPU layer forward cannot fail");
    }

    fn forward_paged(
        &mut self,
        hidden: &mut [f32],
        cfg: &CpuModelConfig,
        rope: &Rope,
        scratch: &mut CpuDecodeScratch,
        paged: (&oktin_backend::PagedBatch, &mut CpuPagedLayer),
        moe_ctx: Option<(
            &mut crate::moe_cache::MoeExpertCache,
            usize,
            oktin_hw::governor::TrimLevel,
        )>,
    ) -> Result<(), String> {
        self.forward_impl(hidden, 0, cfg, rope, scratch, moe_ctx, Some(paged))
    }

    /// Executes one Qwen4-MoE 4-stream Hyper-Connection layer:
    /// `ple` (layer 1) -> `attn_hc` -> (`linear_attn` | `self_attn` + `qsa_indexer` + `sigmoid(gate)`)
    /// -> `post_block_inject` -> `mlp_hc` -> `CpuMoeBlock` -> `post_block_inject`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hyper_tokens<'a, F>(
        &mut self,
        hyper: &mut [f32],
        token_ids: &[u32],
        start_pos: usize,
        cfg: &CpuModelConfig,
        rope: &Rope,
        mut moe_ctx: Option<(
            &mut crate::moe_cache::MoeExpertCache,
            usize,
            oktin_hw::governor::TrimLevel,
        )>,
        ple_row_lookup: F,
    ) where
        F: Fn(usize) -> Option<&'a [u8]>,
    {
        let h = cfg.hidden;
        let hc = cfg.hc_count.max(1);
        let hc_hidden = hc * h;
        let t = hyper.len() / hc_hidden;
        if t == 0 {
            return;
        }

        // 1. Optional Per-Layer N-gram Embedding (layer 1).
        if let Some(ref mut ple) = self.ple {
            let delta = ple.forward_tokens(hyper, token_ids, cfg.rms_eps, ple_row_lookup);
            for (dst, &d) in hyper.iter_mut().zip(&delta) {
                *dst += d;
            }
        }

        // 2. Attention pre-block Hyper-Connection mix.
        let (attn_in, attn_inj) = if let Some(ref ahc) = self.attn_hc {
            ahc.pre_block_mix(hyper, cfg.rms_eps)
        } else {
            let mut mixed = vec![0.0f32; t * h];
            for s in 0..t {
                mixed[s * h..(s + 1) * h].copy_from_slice(&hyper[s * hc_hidden..s * hc_hidden + h]);
            }
            (mixed, Some(vec![1.0f32; t * hc]))
        };

        // 3. Attention block (Gated DeltaNet or Full-Attention + QSA Indexer + sigmoid gate).
        let mut attn_out = vec![0.0f32; t * h];
        if let Some(ref mut gdn) = self.linear_attn {
            gdn.forward_tokens_residual(&attn_in, &mut attn_out, t, h, self.zdr_strict);
        } else {
            let nh = cfg.num_heads;
            let nkv = cfg.num_kv_heads;
            let hd = cfg.head_dim;
            let rdim = cfg.rotary_dim.min(hd);
            let q_out_dim = self.q_w.out_dim();
            let gated = self.attn_output_gate || cfg.output_gate_sigmoid;
            let need_qkv_prep =
                self.q_w.needs_q4_prep() || self.k_w.needs_q4_prep() || self.v_w.needs_q4_prep();
            let inputs: Vec<PreparedInput> = attn_in
                .chunks_exact(h)
                .map(|row| PreparedInput::new_for(row.to_vec(), need_qkv_prep))
                .collect();
            let mut q_raw = vec![0.0f32; t * q_out_dim];
            let mut k_buf = vec![0.0f32; t * nkv * hd];
            let mut v_buf = vec![0.0f32; t * nkv * hd];
            self.q_w.matmul(&inputs, &mut q_raw);
            self.k_w.matmul(&inputs, &mut k_buf);
            self.v_w.matmul(&inputs, &mut v_buf);

            let mut q_buf = vec![0.0f32; t * nh * hd];
            let mut gate_buf = if gated {
                vec![0.0f32; t * nh * hd]
            } else {
                Vec::new()
            };
            if gated {
                for ti in 0..t {
                    for head in 0..nh {
                        let src = ti * q_out_dim + head * hd * 2;
                        let dst = ti * nh * hd + head * hd;
                        q_buf[dst..dst + hd].copy_from_slice(&q_raw[src..src + hd]);
                        gate_buf[dst..dst + hd].copy_from_slice(&q_raw[src + hd..src + hd * 2]);
                    }
                }
            } else {
                q_buf.copy_from_slice(&q_raw[..t * nh * hd]);
            }

            // `q_norm` and `k_norm` already include the +1.0 unit offset from `norm_opt` at load time.
            if let Some(ref qn) = self.q_norm {
                for head_slice in q_buf.chunks_exact_mut(hd) {
                    rmsnorm_inplace(head_slice, qn, cfg.rms_eps);
                }
            }
            if let Some(ref kn) = self.k_norm {
                for head_slice in k_buf.chunks_exact_mut(hd) {
                    rmsnorm_inplace(head_slice, kn, cfg.rms_eps);
                }
            }

            for ti in 0..t {
                let pos = start_pos + ti;
                for head in 0..nh {
                    let off = (ti * nh + head) * hd;
                    rope.apply_partial(&mut q_buf[off..off + hd], pos, rdim);
                }
                for head in 0..nkv {
                    let off = (ti * nkv + head) * hd;
                    rope.apply_partial(&mut k_buf[off..off + hd], pos, rdim);
                }
            }

            self.kv.ensure(nkv, hd, start_pos + t);
            self.kv.truncate(start_pos);
            self.kv.append(t, nkv * hd, &k_buf, &v_buf);

            let scale = 1.0f32 / (hd as f32).sqrt();
            let gqa_ratio = (nh / nkv).max(1);
            let mut ctx_buf = vec![0.0f32; t * nh * hd];

            for ti in 0..t {
                let pos = start_pos + ti;
                let selected = if let (Some(idx_w), Some(idx_st)) =
                    (self.qsa_indexer.as_ref(), self.qsa_state.as_mut())
                {
                    idx_w.step_and_select(
                        idx_st,
                        &attn_in[ti * h..(ti + 1) * h],
                        pos,
                        rope,
                        rdim,
                        cfg.rms_eps,
                    )
                } else {
                    None
                };

                for head in 0..nh {
                    let kv_head = head / gqa_ratio;
                    let qh = &q_buf[(ti * nh + head) * hd..(ti * nh + head + 1) * hd];
                    let kcol = &self.kv.k[kv_head];
                    let vcol = &self.kv.v[kv_head];
                    let out_h = &mut ctx_buf[(ti * nh + head) * hd..(ti * nh + head + 1) * hd];

                    let mut max_s = f32::NEG_INFINITY;
                    let mut sum_exp = 0.0f32;
                    let mut attend_pos = |p: usize| {
                        let kh = &kcol[p * hd..(p + 1) * hd];
                        let vh = &vcol[p * hd..(p + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qh[d] * bf16_to_f32(kh[d]);
                        }
                        let s = dot * scale;
                        if !s.is_finite() {
                            return;
                        }
                        if s > max_s {
                            let corr = if max_s.is_finite() {
                                (max_s - s).exp()
                            } else {
                                0.0
                            };
                            sum_exp = sum_exp * corr + 1.0;
                            for d in 0..hd {
                                out_h[d] = out_h[d] * corr + bf16_to_f32(vh[d]);
                            }
                            max_s = s;
                        } else {
                            let w = (s - max_s).exp();
                            sum_exp += w;
                            for d in 0..hd {
                                out_h[d] += w * bf16_to_f32(vh[d]);
                            }
                        }
                    };
                    if let Some(ref positions) = selected {
                        for &p in positions {
                            if p <= pos {
                                attend_pos(p);
                            }
                        }
                    } else {
                        for p in 0..=pos {
                            attend_pos(p);
                        }
                    }
                    let inv = 1.0 / sum_exp.max(1e-12);
                    for o in out_h.iter_mut().take(hd) {
                        *o *= inv;
                    }
                }
            }

            if gated {
                for (c, &g) in ctx_buf.iter_mut().zip(&gate_buf) {
                    *c *= 1.0f32 / (1.0 + (-g).exp());
                }
            }

            let need_o_prep = self.o_w.needs_q4_prep();
            let o_inputs: Vec<PreparedInput> = ctx_buf
                .chunks_exact(nh * hd)
                .map(|row| PreparedInput::new_for(row.to_vec(), need_o_prep))
                .collect();
            self.o_w.matmul(&o_inputs, &mut attn_out);
        }

        // 4. Attention post-block inject into all 4 streams.
        if let Some(ref inj) = attn_inj {
            crate::hyper_conn::post_block_inject(hyper, &attn_out, inj, hc, h);
        }

        // 5. MLP pre-block Hyper-Connection mix.
        let (mlp_in, mlp_inj) = if let Some(ref mhc) = self.mlp_hc {
            mhc.pre_block_mix(hyper, cfg.rms_eps)
        } else {
            let mut mixed = vec![0.0f32; t * h];
            for s in 0..t {
                mixed[s * h..(s + 1) * h].copy_from_slice(&hyper[s * hc_hidden..s * hc_hidden + h]);
            }
            (mixed, Some(vec![1.0f32; t * hc]))
        };

        // 6. Sparse MoE (+ shared expert) forward.
        let mut mlp_out = vec![0.0f32; t * h];
        if let Some(ref moe_block) = self.moe {
            for (ti, row) in mlp_in.chunks_exact(h).enumerate() {
                let (e_out, active) = moe_block.forward_token(row, cfg.use_gelu_tanh);
                if let Some((ref mut cache, layer_idx, trim_level)) = moe_ctx {
                    for (expert_id, gate_weight) in active {
                        let bytes = moe_block.expert_memory_bytes(expert_id);
                        cache.record_activation_topk(
                            layer_idx,
                            expert_id,
                            gate_weight,
                            trim_level,
                            moe_block.top_k,
                            bytes,
                        );
                    }
                }
                mlp_out[ti * h..(ti + 1) * h].copy_from_slice(&e_out);
            }
        }

        // 7. MLP post-block inject into all 4 streams.
        if let Some(ref inj) = mlp_inj {
            crate::hyper_conn::post_block_inject(hyper, &mlp_out, inj, hc, h);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_impl(
        &mut self,
        hidden: &mut [f32],
        start_pos: usize,
        cfg: &CpuModelConfig,
        rope: &Rope,
        scratch: &mut CpuDecodeScratch,
        mut moe_ctx: Option<(
            &mut crate::moe_cache::MoeExpertCache,
            usize,
            oktin_hw::governor::TrimLevel,
        )>,
        paged: Option<(&oktin_backend::PagedBatch, &mut CpuPagedLayer)>,
    ) -> Result<(), String> {
        let h = cfg.hidden;
        let t = hidden.len() / h;
        let strict_paged = self.zdr_strict && paged.is_some();
        if let Some(ref mut gdn) = self.linear_attn {
            if paged.is_some() {
                return Err("paged linear attention is not supported".into());
            }
            let mut normed = hidden.to_vec();
            for row in normed.chunks_exact_mut(h) {
                rmsnorm_inplace(row, &self.in_norm, cfg.rms_eps);
            }
            gdn.forward_tokens_residual(&normed, hidden, t, h, self.zdr_strict);
            if self.zdr_strict {
                oktin_protocol::zeroize_f32(&mut normed);
            }
            let mlp_norm = self.pre_ffn_norm.as_deref().unwrap_or(&self.post_norm);
            if let Some(ref moe_block) = self.moe {
                for row in hidden.chunks_exact_mut(h) {
                    let normed_row = rmsnorm(row, mlp_norm, cfg.rms_eps);
                    let (mut e_out, active) =
                        moe_block.forward_token(&normed_row, cfg.use_gelu_tanh);
                    if let Some((ref mut cache, layer_idx, trim_level)) = moe_ctx {
                        for (expert_id, gate_weight) in active {
                            let bytes = moe_block
                                .experts
                                .get(expert_id)
                                .map(CpuMoeExpert::memory_bytes)
                                .unwrap_or(1);
                            cache.record_activation_topk(
                                layer_idx,
                                expert_id,
                                gate_weight,
                                trim_level,
                                moe_block.top_k,
                                bytes,
                            );
                        }
                    }
                    if let Some(ref pfn) = self.post_ffn_norm {
                        rmsnorm_inplace(&mut e_out, pfn, cfg.rms_eps);
                    }
                    for (x, p) in row.iter_mut().zip(&e_out) {
                        *x += p;
                    }
                }
                return Ok(());
            }
            let need_ffn_prep = self.gate_w.needs_q4_prep() || self.up_w.needs_q4_prep();
            let need_down_prep = self.down_w.needs_q4_prep();
            let id = cfg.inter_dim;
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
                    let v: Vec<f32> = g
                        .iter()
                        .zip(u)
                        .map(|(&gv, &uv)| {
                            let a = if cfg.use_gelu_tanh {
                                gelu_tanh(gv)
                            } else {
                                gv / (1.0 + (-gv).exp())
                            };
                            a * uv
                        })
                        .collect();
                    PreparedInput::new_for(v, need_down_prep)
                })
                .collect();
            let mut out = vec![0.0f32; t * h];
            self.down_w.matmul(&act, &mut out);
            if let Some(ref pfn) = self.post_ffn_norm {
                for row in out.chunks_exact_mut(h) {
                    rmsnorm_inplace(row, pfn, cfg.rms_eps);
                }
            }
            for (x, p) in hidden.iter_mut().zip(&out) {
                *x += p;
            }
            return Ok(());
        }
        let (qd, kvd, hd) = (cfg.q_dim, cfg.kv_dim, cfg.head_dim);

        let need_qkv_prep =
            self.q_w.needs_q4_prep() || self.k_w.needs_q4_prep() || self.v_w.needs_q4_prep();
        let projected_q_dim = if self.attn_output_gate { qd * 2 } else { qd };
        let mut q = std::mem::take(&mut scratch.q);
        q.resize(t * projected_q_dim, 0.0);
        let mut k = std::mem::take(&mut scratch.k);
        k.resize(t * kvd, 0.0);
        let mut v = std::mem::take(&mut scratch.v);
        v.resize(t * kvd, 0.0);
        if t == 1 {
            let x_src: &[f32] = if cfg.is_encoder_post_ln {
                hidden
            } else {
                if scratch.arena.total_bytes() == 0 {
                    scratch.ensure_arena_for_cfg(cfg);
                }
                let (planned, _) = scratch.arena.planned_and_temp_f32(0, h);
                let inv = rmsnorm_inv(hidden, cfg.rms_eps);
                rmsnorm_scale_slice(hidden, &self.in_norm, inv, planned);
                &*planned
            };
            let x = scratch.prep.prepare(x_src, need_qkv_prep);
            run_qkv_single_fused(&self.q_w, &self.k_w, &self.v_w, x, &mut q, &mut k, &mut v);
        } else {
            let normed = SensitiveInputs::new(
                hidden
                    .chunks_exact(h)
                    .map(|x| {
                        let v = if cfg.is_encoder_post_ln {
                            x.to_vec()
                        } else {
                            rmsnorm(x, &self.in_norm, cfg.rms_eps)
                        };
                        PreparedInput::new_for(v, need_qkv_prep)
                    })
                    .collect(),
                strict_paged,
            );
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
        if self.attn_output_gate {
            let mut q_gate = std::mem::take(&mut scratch.q_gate);
            q_gate.resize(t * qd, 0.0);
            for (token, projected) in q.chunks_exact_mut(projected_q_dim).enumerate() {
                let split = crate::linear_attn::split_qwen35_q_gate(
                    projected,
                    &mut q_gate[token * qd..(token + 1) * qd],
                    cfg.num_heads,
                    hd,
                );
                assert!(split, "invalid fused Qwen3.5 Q/gate projection layout");
            }
            scratch.q_gate = q_gate;
        }
        // Optional per-head QK-Norm (Qwen3, Gemma 3) applied before RoPE.
        if let Some(ref qn) = self.q_norm
            && qn.len() == hd
        {
            for head_slice in q[..t * qd].chunks_exact_mut(hd) {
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
        if !cfg.is_encoder_post_ln {
            let half = rope.rotary_dim / 2;
            if half <= 128 {
                let mut sc = [(0.0f32, 1.0f32); 128];
                for j in 0..t {
                    let pos = paged
                        .as_ref()
                        .map_or(start_pos + j, |(batch, _)| batch.positions[j]);
                    rope.compute_sc(pos, &mut sc[..half]);
                    rope.apply_precomputed(&mut q[j * qd..(j + 1) * qd], &sc[..half]);
                    rope.apply_precomputed(&mut k[j * kvd..(j + 1) * kvd], &sc[..half]);
                }
            } else {
                let mut sc = vec![(0.0f32, 1.0f32); half];
                for j in 0..t {
                    let pos = paged
                        .as_ref()
                        .map_or(start_pos + j, |(batch, _)| batch.positions[j]);
                    rope.compute_sc(pos, &mut sc);
                    rope.apply_precomputed(&mut q[j * qd..(j + 1) * qd], &sc);
                    rope.apply_precomputed(&mut k[j * kvd..(j + 1) * kvd], &sc);
                }
            }
        }

        let n_kv = cfg.num_kv_heads.max(1);
        let n_h = cfg.num_heads.max(1);
        let padded_hd = hd.next_power_of_two();
        let turbo_seed = self.turbo_seed;
        let scale = 1.0 / cfg.query_pre_attn_scalar.unwrap_or(hd as f32).sqrt();
        let attn_softcap = cfg.attn_logit_softcapping.unwrap_or(0.0);
        let mut attn = std::mem::take(&mut scratch.attn);
        attn.resize(t * qd, 0.0);
        attn.fill(0.0);
        let q_ref = &q;
        if let Some((batch, paged)) = paged {
            if let Err(error) =
                paged.append_and_attend(batch, cfg, &k, &v, q_ref, &mut attn, scale, attn_softcap)
            {
                scratch.q = q;
                scratch.k = k;
                scratch.v = v;
                scratch.attn = attn;
                return Err(error);
            }
        } else if turbo_seed != 0 {
            self.turbo_n_kv = n_kv;
            self.turbo_padded_hd = padded_hd;
            self.append_and_attend_turbo(
                &k,
                &v,
                q_ref,
                &mut attn,
                start_pos,
                t,
                cfg,
                n_h,
                n_kv,
                hd,
                padded_hd,
                scale,
                attn_softcap,
            );
        } else {
            // Head-major KV requires K/V rows to be exactly `n_kv` heads of width `hd`.
            assert_eq!(
                kvd,
                n_kv * hd,
                "CPU KV layout requires kv_dim == num_kv_heads * head_dim"
            );
            self.kv.ensure(n_kv, hd, cfg.max_seq);
            self.kv.truncate(start_pos);
            self.kv.append(t, kvd, &k, &v);
            let (kc, vc) = (&self.kv.k, &self.kv.v);
            let avx2 = avx2_fma_token();
            if n_h > n_kv && n_h.is_multiple_of(n_kv) {
                let group = n_h / n_kv;
                let group_elems = group * hd;
                run_in_cpu_pool(|| {
                    attn.par_chunks_mut(group_elems)
                        .enumerate()
                        .for_each(|(gidx, out_grp)| {
                            let j = gidx / n_kv;
                            let kv_h = gidx % n_kv;
                            let seq = if cfg.is_causal {
                                start_pos + j + 1
                            } else {
                                start_pos + t
                            };
                            let q_base = j * qd + kv_h * group_elems;
                            let q_grp = &q_ref[q_base..q_base + group_elems];
                            attn_gqa_group(
                                avx2,
                                q_grp,
                                group,
                                &kc[kv_h],
                                &vc[kv_h],
                                hd,
                                seq,
                                scale,
                                attn_softcap,
                                out_grp,
                            );
                        });
                });
            } else {
                run_in_cpu_pool(|| {
                    attn.par_chunks_mut(hd)
                        .enumerate()
                        .for_each(|(idx, out_h)| {
                            let j = idx / n_h;
                            let head = idx % n_h;
                            let kv_h = (head * n_kv) / n_h;
                            let seq = if cfg.is_causal {
                                start_pos + j + 1
                            } else {
                                start_pos + t
                            };
                            let qh = &q_ref[j * qd + head * hd..j * qd + (head + 1) * hd];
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
            }
        }

        if self.attn_output_gate {
            for token in 0..t {
                let attn_base = token * qd;
                let applied = crate::linear_attn::apply_sigmoid_gate_inplace(
                    &mut attn[attn_base..attn_base + qd],
                    &scratch.q_gate[attn_base..attn_base + qd],
                );
                assert!(applied, "invalid Qwen3.5 attention output-gate layout");
            }
        }
        let need_o_prep = self.o_w.needs_q4_prep();
        let mut proj = std::mem::take(&mut scratch.proj);
        proj.resize(t * h, 0.0);
        if t == 1 {
            let attn_ref = scratch.prep.prepare(&attn, need_o_prep);
            self.o_w.matmul_single(attn_ref, &mut proj);
        } else {
            let attn_in = SensitiveInputs::new(
                attn.chunks_exact(qd)
                    .map(|a| PreparedInput::new_for(a.to_vec(), need_o_prep))
                    .collect(),
                strict_paged,
            );
            self.o_w.matmul(&attn_in, &mut proj);
        }
        if let Some(ref b) = self.o_b {
            for row in proj.chunks_exact_mut(h) {
                for (x, &bi) in row.iter_mut().zip(b) {
                    *x += bi;
                }
            }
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
        if cfg.is_encoder_post_ln {
            for row in hidden.chunks_exact_mut(h) {
                layernorm_inplace(row, &self.in_norm, self.in_norm_b.as_deref(), cfg.rms_eps);
            }
            let id = cfg.inter_dim;
            let need_up_prep = self.up_w.needs_q4_prep();
            let need_down_prep = self.down_w.needs_q4_prep();
            let ffn_in: Vec<PreparedInput> = hidden
                .chunks_exact(h)
                .map(|x| PreparedInput::new_for(x.to_vec(), need_up_prep))
                .collect();
            let mut inter = vec![0.0f32; t * id];
            self.up_w.matmul(&ffn_in, &mut inter);
            for row in inter.chunks_exact_mut(id) {
                if let Some(ref b) = self.up_b {
                    for (x, &bi) in row.iter_mut().zip(b) {
                        *x += bi;
                    }
                }
                for x in row.iter_mut() {
                    *x = gelu_tanh(*x);
                }
            }
            let down_in: Vec<PreparedInput> = inter
                .chunks_exact(id)
                .map(|x| PreparedInput::new_for(x.to_vec(), need_down_prep))
                .collect();
            self.down_w.matmul(&down_in, &mut proj);
            if let Some(ref b) = self.down_b {
                for row in proj.chunks_exact_mut(h) {
                    for (x, &bi) in row.iter_mut().zip(b) {
                        *x += bi;
                    }
                }
            }
            for (x, p) in hidden.iter_mut().zip(&proj) {
                *x += p;
            }
            for row in hidden.chunks_exact_mut(h) {
                layernorm_inplace(
                    row,
                    &self.post_norm,
                    self.post_norm_b.as_deref(),
                    cfg.rms_eps,
                );
            }
            scratch.q = q;
            scratch.k = k;
            scratch.v = v;
            scratch.attn = attn;
            scratch.proj = proj;
            return Ok(());
        }

        let mlp_norm = self.pre_ffn_norm.as_deref().unwrap_or(&self.post_norm);
        if let Some(ref moe_block) = self.moe {
            for row in hidden.chunks_exact_mut(h) {
                let normed_row = rmsnorm(row, mlp_norm, cfg.rms_eps);
                let (mut e_out, active) = moe_block.forward_token(&normed_row, cfg.use_gelu_tanh);
                if let Some((ref mut cache, layer_idx, trim_level)) = moe_ctx {
                    for (expert_id, gate_weight) in active {
                        let bytes = moe_block.expert_memory_bytes(expert_id);
                        cache.record_activation_topk(
                            layer_idx,
                            expert_id,
                            gate_weight,
                            trim_level,
                            moe_block.top_k,
                            bytes,
                        );
                    }
                }
                if let Some(ref pfn) = self.post_ffn_norm {
                    rmsnorm_inplace(&mut e_out, pfn, cfg.rms_eps);
                }
                for (x, p) in row.iter_mut().zip(&e_out) {
                    *x += p;
                }
            }
            scratch.q = q;
            scratch.k = k;
            scratch.v = v;
            scratch.attn = attn;
            scratch.proj = proj;
            return Ok(());
        }

        let need_ffn_prep = self.gate_w.needs_q4_prep() || self.up_w.needs_q4_prep();
        let need_down_prep = self.down_w.needs_q4_prep();
        let id = cfg.inter_dim;
        let use_gelu = cfg.use_gelu_tanh;
        if t == 1 {
            rmsnorm_into(hidden, mlp_norm, cfg.rms_eps, &mut scratch.normed_buf);
            let x = scratch.prep.prepare(&scratch.normed_buf, need_ffn_prep);
            let mut fused = std::mem::take(&mut scratch.fused);
            fused.resize(id, 0.0);
            run_gate_up_single_fused(&self.gate_w, &self.up_w, x, use_gelu, &mut fused);
            let act_ref = scratch.prep.prepare(&fused, need_down_prep);
            self.down_w.matmul_single(act_ref, &mut proj);
            scratch.fused = fused;
        } else {
            let post = SensitiveInputs::new(
                hidden
                    .chunks_exact(h)
                    .map(|x| {
                        PreparedInput::new_for(rmsnorm(x, mlp_norm, cfg.rms_eps), need_ffn_prep)
                    })
                    .collect(),
                strict_paged,
            );
            let mut gate = std::mem::take(&mut scratch.gate);
            gate.resize(t * id, 0.0);
            let mut up = std::mem::take(&mut scratch.up);
            up.resize(t * id, 0.0);
            self.gate_w.matmul(&post, &mut gate);
            self.up_w.matmul(&post, &mut up);
            if !use_gelu {
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma() {
                    // SAFETY: AVX2+FMA availability verified at runtime and slices have length `t * id`.
                    unsafe { silu_mul_inplace_avx2(&mut up[..t * id], &gate[..t * id]) };
                } else {
                    for (u, &g) in up[..t * id].iter_mut().zip(&gate[..t * id]) {
                        *u *= g / (1.0 + (-g).exp());
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for (u, &g) in up[..t * id].iter_mut().zip(&gate[..t * id]) {
                    *u *= g / (1.0 + (-g).exp());
                }
            } else {
                for (u, &g) in up[..t * id].iter_mut().zip(&gate[..t * id]) {
                    *u *= gelu_tanh(g);
                }
            }
            let act = SensitiveInputs::new(
                up[..t * id]
                    .chunks_exact(id)
                    .map(|u| PreparedInput::new_for(u.to_vec(), need_down_prep))
                    .collect(),
                strict_paged,
            );
            self.down_w.matmul(&act, &mut proj);
            if strict_paged {
                oktin_protocol::zeroize_f32(&mut gate);
                oktin_protocol::zeroize_f32(&mut up);
            }
            scratch.gate = gate;
            scratch.up = up;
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
        Ok(())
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

/// Contiguous 3-tier scratch arena (`model` / `planned` / resettable `temp`, `S-103`).
/// Enables single-slice volatile zeroization of transient activations under `ZdrMode::Strict`.
#[derive(Default)]
pub struct CpuScratchArena {
    buf: Vec<u8>,
    model_end: usize,
    planned_end: usize,
    temp_cursor: usize,
}

impl CpuScratchArena {
    #[inline]
    const fn align64(n: usize) -> usize {
        (n + 63) & !63
    }

    pub fn new(model_bytes: usize, planned_bytes: usize, temp_bytes: usize) -> Self {
        let model_end = Self::align64(model_bytes);
        let planned_end = model_end + Self::align64(planned_bytes);
        let total = planned_end + Self::align64(temp_bytes);
        Self {
            buf: vec![0u8; total],
            model_end,
            planned_end,
            temp_cursor: planned_end,
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.buf.len()
    }

    /// Lazily sizes the single backing allocation when current capacity is insufficient.
    #[cold]
    #[inline(never)]
    pub fn ensure_capacity(&mut self, model_bytes: usize, planned_bytes: usize, temp_bytes: usize) {
        let model_end = Self::align64(model_bytes);
        let planned_end = model_end + Self::align64(planned_bytes);
        let total = planned_end + Self::align64(temp_bytes);
        if self.buf.len() < total || self.model_end < model_end || self.planned_end < planned_end {
            *self = Self::new(model_bytes, planned_bytes, temp_bytes);
        }
    }

    #[inline]
    pub fn reset_temp(&mut self) {
        self.temp_cursor = self.planned_end;
    }

    /// Returns a slice inside the `planned` ping-pong interval starting at byte offset `byte_off`.
    #[inline]
    pub fn planned_f32_slice(&mut self, byte_off: usize, len: usize) -> &mut [f32] {
        let start = self.model_end + byte_off;
        let bytes = len * std::mem::size_of::<f32>();
        debug_assert!(start + bytes <= self.planned_end);
        let ptr = self.buf[start..start + bytes].as_mut_ptr() as *mut f32;
        debug_assert!((ptr as usize).is_multiple_of(std::mem::align_of::<f32>()));
        // SAFETY: Alignment verified above and `start + bytes <= self.planned_end <= self.buf.len()`.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }

    /// Bumps the resettable `temp` cursor and returns an `f32` workspace slice.
    #[inline]
    pub fn alloc_temp_f32(&mut self, len: usize) -> Option<&mut [f32]> {
        let bytes = len.checked_mul(std::mem::size_of::<f32>())?;
        let end = self.temp_cursor.checked_add(Self::align64(bytes))?;
        if end > self.buf.len() {
            return None;
        }
        let start = self.temp_cursor;
        self.temp_cursor = end;
        let ptr = self.buf[start..start + bytes].as_mut_ptr() as *mut f32;
        debug_assert!((ptr as usize).is_multiple_of(std::mem::align_of::<f32>()));
        // SAFETY: Alignment verified above and `start + bytes <= end <= self.buf.len()`.
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    /// Borrows disjoint slices from the `planned` and resettable `temp` tiers simultaneously.
    #[inline]
    pub fn planned_and_temp_f32(
        &mut self,
        planned_byte_off: usize,
        len: usize,
    ) -> (&mut [f32], Option<&mut [f32]>) {
        let p_start = self.model_end + planned_byte_off;
        let bytes = len * std::mem::size_of::<f32>();
        debug_assert!(p_start + bytes <= self.planned_end);
        let (head, tail) = self.buf.split_at_mut(self.planned_end);
        let p_ptr = head[p_start..p_start + bytes].as_mut_ptr() as *mut f32;
        debug_assert!((p_ptr as usize).is_multiple_of(std::mem::align_of::<f32>()));
        // SAFETY: `head` and `tail` are disjoint, alignment verified, bounds checked above.
        let planned = unsafe { std::slice::from_raw_parts_mut(p_ptr, len) };
        let t_off = self.temp_cursor - self.planned_end;
        let t_end = t_off + Self::align64(bytes);
        let temp = if t_end <= tail.len() {
            self.temp_cursor = self.planned_end + t_end;
            let t_ptr = tail[t_off..t_off + bytes].as_mut_ptr() as *mut f32;
            debug_assert!((t_ptr as usize).is_multiple_of(std::mem::align_of::<f32>()));
            // SAFETY: `tail` is disjoint from `head`, alignment verified, bounds checked above.
            Some(unsafe { std::slice::from_raw_parts_mut(t_ptr, len) })
        } else {
            None
        };
        (planned, temp)
    }

    /// Volatile zeroization of the entire resettable `temp` slice in one pass.
    #[inline]
    pub fn zeroize_temp(&mut self) {
        if self.planned_end < self.buf.len() {
            oktin_protocol::zeroize_bytes(&mut self.buf[self.planned_end..]);
        }
        self.temp_cursor = self.planned_end;
    }
}

impl Drop for CpuScratchArena {
    fn drop(&mut self) {
        if !self.buf.is_empty() {
            oktin_protocol::zeroize_bytes(&mut self.buf);
        }
    }
}

/// Reusable scratch buffers for CPU layer forward passes (eliminates per-layer heap allocs).
#[derive(Default)]
pub struct CpuDecodeScratch {
    q: Vec<f32>,
    q_gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    fused: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    pub(crate) hidden_buf: Vec<f32>,
    pub(crate) normed_buf: Vec<f32>,
    pub(crate) prep: PreparedScratch,
    pub(crate) seen_buf: Vec<u32>,
    pub(crate) arena: CpuScratchArena,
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
    /// Ensures the contiguous 3-tier `CpuScratchArena` can serve `cfg` without reallocations.
    pub fn ensure_arena_for_cfg(&mut self, cfg: &CpuModelConfig) {
        let model_bytes = cfg.head_dim.saturating_mul(std::mem::size_of::<f32>());
        let planned_bytes = cfg.hidden.saturating_mul(std::mem::size_of::<f32>());
        let temp_bytes = cfg.hidden.saturating_mul(std::mem::size_of::<f32>());
        self.arena
            .ensure_capacity(model_bytes, planned_bytes, temp_bytes);
    }

    pub fn zeroize_and_clear(&mut self) {
        for buf in [
            &mut self.q,
            &mut self.q_gate,
            &mut self.k,
            &mut self.v,
            &mut self.attn,
            &mut self.proj,
            &mut self.fused,
            &mut self.gate,
            &mut self.up,
            &mut self.hidden_buf,
            &mut self.normed_buf,
        ] {
            zeroize_vec_f32(buf);
        }
        self.hidden_buf.shrink_to_fit();
        zeroize_vec_u32(&mut self.seen_buf);
        self.prep.zeroize_and_clear();
        self.arena.zeroize_temp();
    }

    pub fn memory_bytes(&self) -> usize {
        (self.q.capacity()
            + self.q_gate.capacity()
            + self.k.capacity()
            + self.v.capacity()
            + self.attn.capacity()
            + self.proj.capacity()
            + self.fused.capacity()
            + self.gate.capacity()
            + self.up.capacity()
            + self.hidden_buf.capacity()
            + self.normed_buf.capacity()
            + self.seen_buf.capacity())
            * 4
            + self.prep.memory_bytes()
            + self.arena.total_bytes()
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
    scratch.ensure_arena_for_cfg(cfg);
    scratch.arena.reset_temp();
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
            let scalar: f32 = q.iter().zip(&kb).map(|(&a, &b)| a * bf16_to_f32(b)).sum();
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
                .map(|(&x, &b)| x * corr + w * bf16_to_f32(b))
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
            is_causal: true,
            is_encoder_post_ln: false,
            rope_scaling: RopeScaling::None,
            hc_count: 0,
            hc_lowrank: 0,
            norm_topk_prob: true,
            indexer_budget: 0,
            indexer_compress_ratio: 4,
            output_gate_sigmoid: false,
        };
        let rope = Rope::new(hd, cfg.rope_theta);
        let make_w = |rows: usize, cols: usize, seed: usize| -> HostWeight {
            let bytes: Vec<u8> = (0..rows * cols)
                .map(|i| (((i + seed) % 7) as f32 - 3.0) * 0.08)
                .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            HostWeight::from_bf16_with_tier(&bytes, rows, cols, None).expect("make_w")
        };
        let make_layer = || CpuLayer {
            in_norm: vec![1.0f32; hidden],
            in_norm_b: None,
            q_w: make_w(q_dim, hidden, 1),
            q_b: None,
            q_norm: None,
            k_w: make_w(kv_dim, hidden, 2),
            k_b: None,
            k_norm: None,
            v_w: make_w(kv_dim, hidden, 3),
            v_b: None,
            o_w: make_w(hidden, q_dim, 4),
            o_b: None,
            post_norm: vec![1.0f32; hidden],
            post_norm_b: None,
            pre_ffn_norm: None,
            post_ffn_norm: None,
            gate_w: make_w(inter_dim, hidden, 5),
            up_w: make_w(inter_dim, hidden, 6),
            up_b: None,
            down_w: make_w(hidden, inter_dim, 7),
            down_b: None,
            has_gate: true,
            attn_output_gate: false,
            moe: None,
            linear_attn: None,
            attn_hc: None,
            mlp_hc: None,
            ple: None,
            qsa_indexer: None,
            qsa_state: None,
            kv: HeadMajorKv::default(),
            turbo_seed: 0,
            turbo_mode: crate::kv_turbo::TurboQuantMode::I8,
            turbo_n_kv: 0,
            turbo_padded_hd: 0,
            zdr_strict: false,
            k_turbo: Vec::new(),
            k_turbo_scale: Vec::new(),
            v_turbo: Vec::new(),
            v_turbo_scale: Vec::new(),
            k_turbo_blocks: Vec::new(),
            v_turbo_blocks: Vec::new(),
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
            gate_w: HostWeight::from_bf16_with_tier(w, inter, hidden, None).expect("gate_w"),
            up_w: HostWeight::from_bf16_with_tier(w, inter, hidden, None).expect("up_w"),
            down_w: HostWeight::from_bf16_with_tier(d, hidden, inter, None).expect("down_w"),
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
            fused_gate_up: None,
            fused_down: None,
            inter_dim: 0,
            shared_expert: None,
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

    #[test]
    fn bidirectional_attention_differs_from_causal() {
        let h = 4usize;
        let id = 4usize;
        let make_eye = |dim: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(dim * dim * 2);
            for r in 0..dim {
                for c in 0..dim {
                    let v = if r == c { 1.0f32 } else { 0.0f32 };
                    out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
            }
            out
        };
        let eye = make_eye(h);
        let mk_w = || HostWeight::from_bf16_with_tier(&eye, h, h, None).expect("eye");
        let mut layer = CpuLayer {
            in_norm: vec![1.0; h],
            in_norm_b: None,
            q_w: mk_w(),
            q_b: None,
            q_norm: None,
            k_w: mk_w(),
            k_b: None,
            k_norm: None,
            v_w: mk_w(),
            v_b: None,
            o_w: mk_w(),
            o_b: None,
            post_norm: vec![1.0; h],
            post_norm_b: None,
            pre_ffn_norm: None,
            post_ffn_norm: None,
            gate_w: mk_w(),
            up_w: mk_w(),
            up_b: None,
            down_w: mk_w(),
            down_b: None,
            has_gate: true,
            attn_output_gate: false,
            moe: None,
            linear_attn: None,
            attn_hc: None,
            mlp_hc: None,
            ple: None,
            qsa_indexer: None,
            qsa_state: None,
            kv: HeadMajorKv::default(),
            turbo_seed: 0,
            turbo_mode: crate::kv_turbo::TurboQuantMode::I8,
            turbo_n_kv: 0,
            turbo_padded_hd: 0,
            zdr_strict: false,
            k_turbo: Vec::new(),
            k_turbo_scale: Vec::new(),
            v_turbo: Vec::new(),
            v_turbo_scale: Vec::new(),
            k_turbo_blocks: Vec::new(),
            v_turbo_blocks: Vec::new(),
        };
        let rope = Rope::new_partial(h, h, 10000.0);
        let base_cfg = CpuModelConfig {
            hidden: h,
            q_dim: h,
            kv_dim: h,
            inter_dim: id,
            vocab: 8,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: h,
            rotary_dim: h,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq: 16,
            rmsnorm_unit_offset: false,
            scale_embeddings: false,
            use_gelu_tanh: false,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            is_moe: false,
            is_causal: true,
            is_encoder_post_ln: false,
            rope_scaling: RopeScaling::None,
            hc_count: 0,
            hc_lowrank: 0,
            norm_topk_prob: true,
            indexer_budget: 0,
            indexer_compress_ratio: 4,
            output_gate_sigmoid: false,
        };
        let a = vec![1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0];
        let (mut ca, mut cb) = (a.clone(), b.clone());
        layer.forward(&mut ca, 0, &base_cfg, &rope);
        layer.clear();
        layer.forward(&mut cb, 0, &base_cfg, &rope);
        // Causal: token 0 must be invariant to token 1 changes.
        for i in 0..h {
            assert!((ca[i] - cb[i]).abs() < 1e-5);
        }
        let mut bi_cfg = base_cfg;
        bi_cfg.is_causal = false;
        let (mut ba, mut bb) = (a, b);
        layer.clear();
        layer.forward(&mut ba, 0, &bi_cfg, &rope);
        layer.clear();
        layer.forward(&mut bb, 0, &bi_cfg, &rope);
        // Bidirectional: token 0 must depend on token 1.
        let diff: f32 = (0..h).map(|i| (ba[i] - bb[i]).abs()).sum();
        assert!(
            diff > 1e-3,
            "expected bidirectional diff > 1e-3, got {diff}"
        );
    }

    #[test]
    fn test_gdn_constant_state_and_zeroize_clear() {
        let gdn_cfg = crate::linear_attn::GatedDeltaNetConfig {
            num_heads: 1,
            head_dim: 4,
            conv_kernel: 2,
            rms_eps: 1e-5,
        };
        let qkv_w = HostWeight::Bf16 {
            data: vec![0u8; 12 * 4 * 2],
            out_dim: 12,
            in_dim: 4,
        };
        let out_w = HostWeight::Bf16 {
            data: vec![0u8; 4 * 4 * 2],
            out_dim: 4,
            in_dim: 4,
        };
        let mut gdn = CpuLinearAttn {
            in_proj_qkv: qkv_w,
            in_proj_a: None,
            in_proj_b: None,
            conv1d_w: vec![0.1; 12 * 2],
            conv1d_b: None,
            out_proj: out_w,
            a_log: vec![0.0; 1],
            dt_bias: vec![0.0; 1],
            state: crate::linear_attn::GatedDeltaNetState::new(gdn_cfg),
            snapshot: None,
            gdn_radix: oktin_kv::radix::RadixPrefixTree::new(),
            allow_prefix_cache: false,
        };
        let b0 = gdn.memory_bytes();
        let normed = vec![1.0, 2.0, 3.0, 4.0, 0.5, -0.5, 1.5, -1.5];
        let mut hidden = normed.clone();
        gdn.forward_tokens_residual(&normed, &mut hidden, 2, 4, true);
        assert_eq!(gdn.memory_bytes(), b0);
        gdn.save_snapshot();
        assert!(gdn.restore_snapshot());
        gdn.clear();
        assert!(gdn.state.state.iter().all(|&v| v == 0.0));
        assert!(gdn.state.conv_state.iter().all(|&v| v == 0.0));
        assert!(gdn.snapshot.is_none());
    }

    #[test]
    fn test_gdn_layer_loads_without_self_attn_and_runs_mlp() {
        use oktin_loader::{LoaderError, ModelFormat, ModelMetadata, TensorDtype, TensorEntry};
        struct MockGdn {
            meta: ModelMetadata,
            entries: Vec<TensorEntry>,
            data: Vec<u8>,
        }
        impl ModelFormatLoader for MockGdn {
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
                let s = e.data_offset as usize;
                Ok(&self.data[s..s + e.byte_len])
            }
            fn advise_tensor(&self, _name: &str, _hint: AdviceHint) -> Result<(), LoaderError> {
                Ok(())
            }
        }
        let (h, id) = (4usize, 4usize);
        let mut data = Vec::new();
        let mut entries = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>, val: f32| {
            let n: usize = shape.iter().product();
            let offset = data.len() as u64;
            for _ in 0..n {
                data.extend_from_slice(&val.to_le_bytes());
            }
            entries.push(TensorEntry {
                name: name.to_string(),
                dtype: TensorDtype::F32,
                shape,
                data_offset: offset,
                byte_len: n * 4,
                quant_meta: None,
            });
        };
        push("model.layers.0.input_layernorm.weight", vec![h], 1.0);
        push(
            "model.layers.0.post_attention_layernorm.weight",
            vec![h],
            1.0,
        );
        push(
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            vec![12, h],
            0.1,
        );
        push("model.layers.0.linear_attn.conv1d.weight", vec![12, 2], 0.2);
        push(
            "model.layers.0.linear_attn.out_proj.weight",
            vec![h, 4],
            0.1,
        );
        push("model.layers.0.mlp.gate_proj.weight", vec![id, h], 0.2);
        push("model.layers.0.mlp.up_proj.weight", vec![id, h], 0.2);
        push("model.layers.0.mlp.down_proj.weight", vec![h, id], 0.2);
        let loader = MockGdn {
            meta: ModelMetadata {
                format: ModelFormat::SafeTensors,
                model_type: "qwen3_5".to_string(),
                hidden_size: h as u32,
                layer_count: 1,
                num_attention_heads: 1,
                num_key_value_heads: 1,
                intermediate_size: id as u32,
                rms_norm_eps: 1e-5,
                ..ModelMetadata::default()
            },
            entries,
            data,
        };
        let mut layer = CpuLayer::load(&loader, 0, false).expect("GDN layer without self_attn");
        assert!(layer.linear_attn.is_some());
        let b0 = layer.memory_bytes();
        let cfg = CpuModelConfig::from_loader(&loader, 16).expect("cfg");
        let rope = Rope::new_partial(h, h, 10000.0);
        let orig = vec![1.0, -0.5, 0.25, 0.75, -1.0, 0.5, 0.0, 1.0];
        let mut hidden = orig.clone();
        layer.forward(&mut hidden, 0, &cfg, &rope);
        assert_eq!(layer.memory_bytes(), b0);
        assert!(hidden.iter().all(|v| v.is_finite()));
        assert!(hidden.iter().zip(&orig).any(|(a, b)| (a - b).abs() > 1e-4));
    }

    #[test]
    fn test_qwen35_full_attention_output_gate_forward() {
        use oktin_loader::{
            LinearAttentionConfig, LoaderError, ModelFormat, ModelMetadata, TensorDtype,
            TensorEntry,
        };
        struct MockGatedAttention {
            meta: ModelMetadata,
            entries: Vec<TensorEntry>,
            data: Vec<u8>,
        }
        impl ModelFormatLoader for MockGatedAttention {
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

        let h = 8usize;
        let mut data = Vec::new();
        let mut entries = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>, values: &[f32]| {
            assert_eq!(values.len(), shape.iter().product::<usize>());
            let offset = data.len() as u64;
            for value in values {
                data.extend_from_slice(&value.to_le_bytes());
            }
            entries.push(TensorEntry {
                name: name.to_string(),
                dtype: TensorDtype::F32,
                shape,
                data_offset: offset,
                byte_len: values.len() * 4,
                quant_meta: None,
            });
        };
        push(
            "model.layers.0.input_layernorm.weight",
            vec![h],
            &vec![1.0; h],
        );
        push(
            "model.layers.0.post_attention_layernorm.weight",
            vec![h],
            &vec![1.0; h],
        );
        // Fused per-head Q/gate projection: Q rows followed by their gate rows (one head).
        let q_gate_values: Vec<f32> = (0..2 * h)
            .flat_map(|row| {
                let value = if row < h {
                    0.25
                } else if (row - h) % 2 == 0 {
                    2.0
                } else {
                    -2.0
                };
                std::iter::repeat_n(value, h)
            })
            .collect();
        push(
            "model.layers.0.self_attn.q_proj.weight",
            vec![2 * h, h],
            &q_gate_values,
        );
        push(
            "model.layers.0.self_attn.k_proj.weight",
            vec![h, h],
            &vec![0.125; h * h],
        );
        push(
            "model.layers.0.self_attn.v_proj.weight",
            vec![h, h],
            &vec![0.125; h * h],
        );
        let identity: Vec<f32> = (0..h)
            .flat_map(|row| (0..h).map(move |col| if row == col { 1.0 } else { 0.0 }))
            .collect();
        push(
            "model.layers.0.self_attn.o_proj.weight",
            vec![h, h],
            &identity,
        );
        push(
            "model.layers.0.mlp.gate_proj.weight",
            vec![h, h],
            &vec![0.0; h * h],
        );
        push(
            "model.layers.0.mlp.up_proj.weight",
            vec![h, h],
            &vec![0.0; h * h],
        );
        push(
            "model.layers.0.mlp.down_proj.weight",
            vec![h, h],
            &vec![0.0; h * h],
        );
        let loader = MockGatedAttention {
            meta: ModelMetadata {
                format: ModelFormat::SafeTensors,
                model_type: "qwen3_5".to_string(),
                hidden_size: h as u32,
                layer_count: 1,
                num_attention_heads: 1,
                num_key_value_heads: 1,
                head_dim: Some(h),
                intermediate_size: h as u32,
                rms_norm_eps: 1e-6,
                layer_types: vec!["full_attention".to_string()],
                linear_attention: Some(LinearAttentionConfig {
                    conv_kernel_dim: 4,
                    num_key_heads: 1,
                    num_value_heads: 1,
                    key_head_dim: h,
                    value_head_dim: h,
                    full_attention_interval: 1,
                    attn_output_gate: true,
                }),
                ..ModelMetadata::default()
            },
            entries,
            data,
        };
        let mut layer = CpuLayer::load(&loader, 0, false).expect("gated attention layer");
        assert!(layer.attn_output_gate);
        let cfg = CpuModelConfig::from_loader(&loader, 8).expect("cfg");
        let rope = Rope::new_partial(h, h, 10_000_000.0);
        let mut hidden = vec![1.0; h];
        layer.forward(&mut hidden, 0, &cfg, &rope);
        for (i, value) in hidden.iter().enumerate() {
            let gate = if i % 2 == 0 { 16.0f32 } else { -16.0 };
            let expected = 1.0 + 1.0 / (1.0 + (-gate).exp());
            assert!(
                (value - expected).abs() < 1e-5,
                "i={i}: {value} vs {expected}"
            );
        }
    }

    #[test]
    fn test_load_phase_timings_merge_saturate_and_format() {
        use std::time::Duration;
        let mut a = LoadPhaseTimings {
            mmap_read: Duration::from_millis(12),
            quantize: Duration::from_millis(340),
            h2d_upload: Duration::from_millis(56),
            cache_write: Duration::from_millis(78),
            cache_hits: 3,
            cache_misses: 5,
        };
        let b = LoadPhaseTimings {
            mmap_read: Duration::from_millis(8),
            quantize: Duration::from_millis(60),
            h2d_upload: Duration::from_millis(44),
            cache_write: Duration::from_millis(22),
            cache_hits: 2,
            cache_misses: 4,
        };
        a.merge(&b);
        assert_eq!(a.mmap_read, Duration::from_millis(20));
        assert_eq!(a.quantize, Duration::from_millis(400));
        assert_eq!(a.h2d_upload, Duration::from_millis(100));
        assert_eq!(a.cache_write, Duration::from_millis(100));
        assert_eq!(a.cache_hits, 5);
        assert_eq!(a.cache_misses, 9);
        assert_eq!(
            a.format_summary(Duration::from_millis(650)),
            "mmap_read=20ms quantize=400ms h2d_upload=100ms cache_write=100ms total=650ms (cache_hits=5 cache_misses=9)"
        );

        // Saturating overflow guard
        let mut sat = LoadPhaseTimings {
            mmap_read: Duration::MAX,
            quantize: Duration::MAX,
            h2d_upload: Duration::MAX,
            cache_write: Duration::MAX,
            cache_hits: usize::MAX,
            cache_misses: usize::MAX,
        };
        sat.merge(&b);
        assert_eq!(sat.mmap_read, Duration::MAX);
        assert_eq!(sat.cache_hits, usize::MAX);
        assert_eq!(sat.cache_misses, usize::MAX);
    }

    #[test]
    fn test_cpu_layer_load_timings_cache_hit_miss_and_nocache() {
        use oktin_loader::{LoaderError, ModelFormat, ModelMetadata, TensorDtype, TensorEntry};
        struct MiniLoader {
            meta: ModelMetadata,
            entries: Vec<TensorEntry>,
            data: Vec<u8>,
        }
        impl ModelFormatLoader for MiniLoader {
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
                Ok(&self.data[e.data_offset as usize..e.data_offset as usize + e.byte_len])
            }
            fn advise_tensor(&self, _name: &str, _hint: AdviceHint) -> Result<(), LoaderError> {
                Ok(())
            }
        }
        let hidden = 64usize;
        let mut data = Vec::new();
        let mut entries = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>| {
            let byte_len = shape.iter().product::<usize>() * 2;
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
        push("layers.0.input_layernorm.weight", vec![hidden]);
        push("layers.0.self_attn.q_proj.weight", vec![hidden, hidden]);
        push("layers.0.self_attn.k_proj.weight", vec![hidden, hidden]);
        push("layers.0.self_attn.v_proj.weight", vec![hidden, hidden]);
        push("layers.0.self_attn.o_proj.weight", vec![hidden, hidden]);
        push("layers.0.post_attention_layernorm.weight", vec![hidden]);
        push("layers.0.mlp.gate_proj.weight", vec![hidden, hidden]);
        push("layers.0.mlp.up_proj.weight", vec![hidden, hidden]);
        push("layers.0.mlp.down_proj.weight", vec![hidden, hidden]);
        let loader = MiniLoader {
            meta: ModelMetadata {
                format: ModelFormat::SafeTensors,
                model_type: "qwen3".to_string(),
                hidden_size: hidden as u32,
                layer_count: 1,
                vocab_size: 32,
                num_attention_heads: 1,
                num_key_value_heads: 1,
                head_dim: Some(64),
                rms_norm_eps: 1e-6,
                rope_theta: 10000.0,
                partial_rotary_factor: 1.0,
                max_position_embeddings: Some(128),
                tie_word_embeddings: true,
                ..Default::default()
            },
            entries,
            data,
        };
        // 1. No cache: cache_hits and cache_misses must both stay 0
        let mut t_nocache = LoadPhaseTimings::default();
        let _ =
            CpuLayer::load_with_cache_timings(&loader, 0, true, None, None, Some(&mut t_nocache))
                .expect("nocache load");
        assert_eq!(t_nocache.cache_hits, 0);
        assert_eq!(t_nocache.cache_misses, 0);

        // 2. Populate cache via writer, then verify cache_hits > 0 on reload
        let dir = std::env::temp_dir().join(format!("oktin_pr0_timings_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cache_path = dir.join("layer0.oktin");
        let fp = oktin_loader::q4_cache::compute_fingerprint("pr0-test", 4096, 7);
        let mut writer = oktin_loader::q4_cache::Q4CacheWriter::create(
            &cache_path,
            fp,
            oktin_loader::q4_cache::Q4CacheMetadata::default(),
        )
        .unwrap();
        let mut t_write = LoadPhaseTimings::default();
        let _ = CpuLayer::load_with_cache_timings(
            &loader,
            0,
            true,
            None,
            Some(&mut writer),
            Some(&mut t_write),
        )
        .expect("write cache load");
        writer.finish().unwrap();
        assert_eq!(t_write.cache_hits, 0);
        assert_eq!(t_write.cache_misses, 0);

        let cache = oktin_loader::q4_cache::Q4CacheMmap::open(&cache_path, fp).unwrap();
        let mut t_hit = LoadPhaseTimings::default();
        let _ = CpuLayer::load_with_cache_timings(
            &loader,
            0,
            true,
            Some(&cache),
            None,
            Some(&mut t_hit),
        )
        .expect("hit cache load");
        assert_eq!(t_hit.cache_hits, 7);
        assert_eq!(t_hit.cache_misses, 0);
        drop(cache);

        // Partial/empty cache (valid header + fingerprint, missing layer 0 tensors) exercises cache_misses > 0.
        let miss_cache_path = dir.join("miss.q4cache");
        let miss_writer = oktin_loader::q4_cache::Q4CacheWriter::create(
            &miss_cache_path,
            fp,
            oktin_loader::q4_cache::Q4CacheMetadata::default(),
        )
        .unwrap();
        miss_writer.finish().unwrap();
        let miss_cache = oktin_loader::q4_cache::Q4CacheMmap::open(&miss_cache_path, fp).unwrap();
        let mut t_miss = LoadPhaseTimings::default();
        let _ = CpuLayer::load_with_cache_timings(
            &loader,
            0,
            true,
            Some(&miss_cache),
            None,
            Some(&mut t_miss),
        )
        .expect("miss cache load");
        assert_eq!(t_miss.cache_hits, 0);
        assert_eq!(t_miss.cache_misses, 7);
        drop(miss_cache);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_q4_tiled4_avx2_vs_scalar_parity() {
        let cases = [
            (1, 64),
            (3, 64),
            (4, 64),
            (5, 128),
            (8, 64),
            (12, 128),
            (13, 128),
            (64, 256),
            (67, 256),
            (256, 512),
            (259, 512),
        ];
        for &(out_dim, in_dim) in &cases {
            let mut raw = Vec::with_capacity(out_dim * in_dim * 2);
            for r in 0..out_dim {
                for c in 0..in_dim {
                    let v = (((r * 53 + c * 17 + 3) % 101) as f32 - 50.0) * 0.015;
                    let bits = ((v.to_bits().wrapping_add(0x8000)) >> 16) as u16;
                    raw.extend_from_slice(&bits.to_le_bytes());
                }
            }
            let x_vals: Vec<f32> = (0..in_dim)
                .map(|i| (((i * 31 + 11) % 61) as f32 - 30.0) * 0.02)
                .collect();
            let x2_vals: Vec<f32> = (0..in_dim)
                .map(|i| (((i * 19 + 5) % 47) as f32 - 23.0) * 0.025)
                .collect();
            let x3_vals: Vec<f32> = (0..in_dim)
                .map(|i| (((i * 41 + 13) % 71) as f32 - 35.0) * 0.018)
                .collect();

            let rm_w = HostWeight::from_bf16(&raw, out_dim, in_dim, true);
            let mut t4_w = HostWeight::from_bf16(&raw, out_dim, in_dim, true);
            t4_w.repack_q4_4row_tiles();

            // Verify single-pass tiled cache loader matches in-place repacked weights.
            let HostWeight::Q4(ref rm_m) = rm_w else {
                panic!("expected Q4");
            };
            let scales_bf16 = rm_m.scales_to_bf16_bytes();
            let cached_rm = HostWeight::Q4(
                Q4Matrix::from_raw_bf16_scales(&rm_m.packed, &scales_bf16, out_dim, in_dim)
                    .expect("cached_rm"),
            );
            let cached_t4 = HostWeight::Q4(
                Q4Matrix::from_raw_bf16_scales_tiled4(&rm_m.packed, &scales_bf16, out_dim, in_dim)
                    .expect("cached_t4"),
            );

            // Reference: scalar Q4 dot product (compare tiled-4 AVX2 against row-major AVX2,
            // cached tiled-4 against cached row-major, and exact-q8 AVX2 against f32 scalar).
            let mut prep = PreparedScratch::default();
            let x_ref = prep.prepare(&x_vals, true);
            let mut rm_out = vec![0.0f32; out_dim];
            let mut t4_out = vec![0.0f32; out_dim];
            let mut cache_rm_out = vec![0.0f32; out_dim];
            let mut cache_t4_out = vec![0.0f32; out_dim];
            rm_w.matmul_single(x_ref, &mut rm_out);
            t4_w.matmul_single(x_ref, &mut t4_out);
            cached_rm.matmul_single(x_ref, &mut cache_rm_out);
            cached_t4.matmul_single(x_ref, &mut cache_t4_out);

            let scalar_out = rm_m.matvec(&x_vals);
            for r in 0..out_dim {
                let err_rm_t4 = (rm_out[r] - t4_out[r]).abs();
                assert!(
                    err_rm_t4 <= 1e-6,
                    "({out_dim}x{in_dim}) row {r} rm vs tiled4: {} vs {} (err={err_rm_t4})",
                    rm_out[r],
                    t4_out[r]
                );
                let t4_is_tiled = matches!(&t4_w, HostWeight::Q4(m) if m.tiled_4row);
                let HostWeight::Q4(ref cached_t4_m) = cached_t4 else {
                    panic!("expected Q4");
                };
                if t4_is_tiled || !cached_t4_m.tiled_4row {
                    let err_cache = (cache_rm_out[r] - cache_t4_out[r]).abs();
                    assert!(
                        err_cache <= 1e-6,
                        "({out_dim}x{in_dim}) row {r} cached_rm vs cached_t4: {} vs {} (err={err_cache})",
                        cache_rm_out[r],
                        cache_t4_out[r]
                    );
                } else {
                    // On non-tiled platforms (e.g. ARM64 NEON/dotprod) with out_dim >= 4, a forced
                    // tiled-4 matrix falls back to FP32 scalar while row-major uses NEON sdot
                    // (INT8 activations), so verify cached_t4 matches its own FP32 scalar dot.
                    let expected_scalar = cached_t4_m.dot_row_scalar(r, &x_vals);
                    let err_cache = (cache_t4_out[r] - expected_scalar).abs();
                    assert!(
                        err_cache <= 1e-6,
                        "({out_dim}x{in_dim}) row {r} cached_t4 vs scalar: {} vs {} (err={err_cache})",
                        cache_t4_out[r],
                        expected_scalar
                    );
                }
                // Direct scalar parity on tiled Q4Matrix (q8_eo vs f32 scales with sqrt(in_dim),
                // and exact 0.0 error vs row-major AVX2).
                let dot_single = t4_w.dot_row(r, x_ref);
                assert!(
                    (dot_single - rm_out[r]).abs() <= 1e-6,
                    "({out_dim}x{in_dim}) row {r} dot_row mismatch: {dot_single} vs {}",
                    rm_out[r]
                );
                let HostWeight::Q4(ref t4_m) = t4_w else {
                    panic!("expected Q4");
                };
                assert!(
                    (t4_m.dot_row_scalar(r, &x_vals) - scalar_out[r]).abs() <= 1e-6,
                    "({out_dim}x{in_dim}) row {r} scalar tiled mismatch"
                );
            }

            // Direct AVX2 tiled-4 vs f32 scalar parity (`max_abs_err <= 1e-4`) using exact q8-grid inputs.
            let x_exact: Vec<f32> = (0..in_dim)
                .map(|i| {
                    if i % Q4_GROUP_SIZE == 0 {
                        1.0
                    } else {
                        (((i * 13 + 3) % 17) as f32 - 8.0) / 127.0
                    }
                })
                .collect();
            let x_exact_ref = prep.prepare(&x_exact, true);
            let mut t4_exact = vec![0.0f32; out_dim];
            t4_w.matmul_single(x_exact_ref, &mut t4_exact);
            let scalar_exact = rm_m.matvec(&x_exact);
            for r in 0..out_dim {
                let err = (t4_exact[r] - scalar_exact[r]).abs();
                assert!(
                    err <= 1e-4,
                    "({out_dim}x{in_dim}) row {r} tiled4 AVX2 vs f32 scalar err={err} ({} vs {})",
                    t4_exact[r],
                    scalar_exact[r]
                );
            }

            // Explicitly exercise AVX2 8-row (2-tile) kernel even on AVX-512 VNNI hosts.
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() && out_dim >= 8 {
                let HostWeight::Q4(ref t4_m) = t4_w else {
                    panic!("expected Q4");
                };
                let mut out8 = [0.0f32; 8];
                // SAFETY: AVX2+FMA checked, `t4_m.tiled_4row`, `r0 = 0` is 8-row aligned, `7 < (out_dim & !3)`.
                unsafe { dot_q4_g64_avx2_8rows(q4_view(t4_m), 0, q8_view(x_exact_ref), &mut out8) };
                for (r, &got) in out8.iter().enumerate() {
                    let err = (got - scalar_exact[r]).abs();
                    assert!(
                        err <= 1e-4,
                        "({out_dim}x{in_dim}) row {r} avx2_8rows vs f32 scalar err={err} ({got} vs {})",
                        scalar_exact[r]
                    );
                }
                if out_dim >= 16 {
                    let mut out8_hi = [0.0f32; 8];
                    // SAFETY: AVX2+FMA checked, `t4_m.tiled_4row`, `r0 = 8` is 8-row aligned, `15 < (out_dim & !3)`.
                    unsafe {
                        dot_q4_g64_avx2_8rows(q4_view(t4_m), 8, q8_view(x_exact_ref), &mut out8_hi)
                    };
                    for (r, &got) in out8_hi.iter().enumerate() {
                        let err = (got - scalar_exact[8 + r]).abs();
                        assert!(
                            err <= 1e-4,
                            "({out_dim}x{in_dim}) row {} avx2_8rows r0=8 vs f32 scalar err={err} ({got} vs {})",
                            8 + r,
                            scalar_exact[8 + r]
                        );
                    }
                }
            }

            // Multi-token prefill (t=3 exercises both 2x2 and odd-token dot_row paths).
            let xs = vec![
                PreparedInput::new_for(x_vals.clone(), true),
                PreparedInput::new_for(x2_vals, true),
                PreparedInput::new_for(x3_vals, true),
            ];
            let mut rm_prefill = vec![0.0f32; 3 * out_dim];
            let mut t4_prefill = vec![0.0f32; 3 * out_dim];
            rm_w.matmul(&xs, &mut rm_prefill);
            t4_w.matmul(&xs, &mut t4_prefill);
            for (i, (&a, &b)) in rm_prefill.iter().zip(&t4_prefill).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-4,
                    "({out_dim}x{in_dim}) prefill idx {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn test_fused_qkv_and_gate_up_single_barrier_parity() {
        let make_q4_tiled = |od: usize, id: usize, seed: usize| -> HostWeight {
            let mut raw = Vec::with_capacity(od * id * 2);
            for r in 0..od {
                for c in 0..id {
                    let v = (((r * 43 + c * 29 + seed * 17) % 89) as f32 - 44.0) * 0.02;
                    let bits = ((v.to_bits().wrapping_add(0x8000)) >> 16) as u16;
                    raw.extend_from_slice(&bits.to_le_bytes());
                }
            }
            let mut w = HostWeight::from_bf16(&raw, od, id, true);
            w.repack_q4_4row_tiles();
            w
        };

        for &(qd, kvd, inter, in_dim) in &[(256, 128, 384, 256), (131, 67, 261, 128)] {
            let q_w = make_q4_tiled(qd, in_dim, 1);
            let k_w = make_q4_tiled(kvd, in_dim, 2);
            let v_w = make_q4_tiled(kvd, in_dim, 3);
            let gate_w = make_q4_tiled(inter, in_dim, 4);
            let up_w = make_q4_tiled(inter, in_dim, 5);

            let x_vals: Vec<f32> = (0..in_dim)
                .map(|i| (((i * 23 + 9) % 59) as f32 - 29.0) * 0.03)
                .collect();
            let mut prep = PreparedScratch::default();
            let x = prep.prepare(&x_vals, true);

            // 1. Fused QKV vs sequential per-projection matmul_single
            let (mut q_seq, mut k_seq, mut v_seq) =
                (vec![0.0f32; qd], vec![0.0f32; kvd], vec![0.0f32; kvd]);
            q_w.matmul_single(x, &mut q_seq);
            k_w.matmul_single(x, &mut k_seq);
            v_w.matmul_single(x, &mut v_seq);

            let (mut q_fused, mut k_fused, mut v_fused) =
                (vec![0.0f32; qd], vec![0.0f32; kvd], vec![0.0f32; kvd]);
            run_qkv_single_fused(
                &q_w,
                &k_w,
                &v_w,
                x,
                &mut q_fused,
                &mut k_fused,
                &mut v_fused,
            );

            for (name, seq, fused) in [
                ("Q", &q_seq[..], &q_fused[..]),
                ("K", &k_seq[..], &k_fused[..]),
                ("V", &v_seq[..], &v_fused[..]),
            ] {
                for (i, (&a, &b)) in seq.iter().zip(fused).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-5,
                        "QKV {name} mismatch at {i}: seq={a} vs fused={b}"
                    );
                }
            }

            // 2. Fused Gate+Up vs sequential per-projection matmul_single (both SiLU and GELU)
            for use_gelu in [false, true] {
                let mut g_seq = vec![0.0f32; inter];
                let mut u_seq = vec![0.0f32; inter];
                gate_w.matmul_single(x, &mut g_seq);
                up_w.matmul_single(x, &mut u_seq);
                let expected: Vec<f32> = g_seq
                    .iter()
                    .zip(&u_seq)
                    .map(|(&g, &u)| {
                        u * if use_gelu {
                            gelu_tanh(g)
                        } else {
                            g / (1.0 + (-g).exp())
                        }
                    })
                    .collect();

                let mut fused = vec![0.0f32; inter];
                run_gate_up_single_fused(&gate_w, &up_w, x, use_gelu, &mut fused);
                for (i, (&a, &b)) in expected.iter().zip(&fused).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-5,
                        "Gate+Up (gelu={use_gelu}) mismatch at {i}: seq={a} vs fused={b}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_simd_silu_softcap_rmsnorm_and_batch5_parity() {
        // 1. silu_mul_inplace edge cases: len % 8 != 0, -1e30, -1e38, -inf, +1e30, NaN
        let g = [
            -1e38_f32,
            -1e30,
            f32::NEG_INFINITY,
            -88.5,
            -5.0,
            -0.5,
            0.0,
            0.5,
            5.0,
            88.5,
            1e30,
            f32::NAN,
            -1.25,
        ];
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            let u_init = [1.5_f32; 13];
            let mut u_got = u_init;
            // SAFETY: AVX2+FMA verified above.
            unsafe { silu_mul_inplace_avx2(&mut u_got, &g) };
            for (i, (&gv, &got)) in g.iter().zip(&u_got).enumerate() {
                if gv.is_nan() {
                    assert!(got.is_nan(), "silu must preserve NaN at {i}, got {got}");
                } else if gv < -88.0 {
                    assert_eq!(
                        got, 0.0,
                        "silu({gv}) must underflow to 0.0 at {i}, got {got}"
                    );
                } else {
                    let expected = u_init[i] * (gv / (1.0 + (-gv).exp()));
                    let tol = 1e-4 * (1.0 + expected.abs());
                    assert!(
                        (got - expected).abs() <= tol,
                        "silu mismatch at {i} (g={gv}): got={got} expected={expected}"
                    );
                }
            }
        }

        // 2. softcap_slice_inplace parity including tail (len = 13) and extreme values
        let mut sc = g;
        softcap_slice_inplace(&mut sc, 30.0);
        for (i, (&orig, &got)) in g.iter().zip(&sc).enumerate() {
            if orig.is_nan() {
                assert!(got.is_nan(), "softcap must preserve NaN at {i}");
            } else {
                let expected = softcap(orig, 30.0);
                assert!(
                    (got - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                    "softcap mismatch at {i} (x={orig}): got={got} expected={expected}"
                );
            }
        }

        // 3. rmsnorm_into parity with len % 16 != 0 (len = 29)
        let x: Vec<f32> = (0..29).map(|i| ((i as f32) - 14.0) * 0.13).collect();
        let w: Vec<f32> = (0..29).map(|i| 0.8 + (i as f32) * 0.02).collect();
        let mut out = vec![0.0f32; 29];
        rmsnorm_into(&x, &w, 1e-6, &mut out);
        let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 29.0;
        let inv = (1.0 / (mean_sq + 1e-6).sqrt()) as f32;
        for i in 0..29 {
            let expected = x[i] * inv * w[i];
            assert!(
                (out[i] - expected).abs() <= 1e-5,
                "rmsnorm mismatch at {i}: got={} expected={expected}",
                out[i]
            );
        }

        // 4. Batched matmul with t = 5 (exercises j + 4 <= t VNNI 4x4 / AVX2 2x2 paths)
        let (od, id, t) = (12usize, 128usize, 5usize);
        let mut raw = Vec::with_capacity(od * id * 2);
        for r in 0..od {
            for c in 0..id {
                let v = (((r * 19 + c * 11) % 37) as f32 - 18.0) * 0.04;
                raw.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        let mut w_t4 = HostWeight::Q4(Q4Matrix::from_bf16_bytes(&raw, od, id).unwrap());
        w_t4.repack_q4_4row_tiles();
        let xs: Vec<PreparedInput> = (0..t)
            .map(|j| {
                let xv: Vec<f32> = (0..id)
                    .map(|c| (((j * 13 + c * 5) % 29) as f32 - 14.0) * 0.05)
                    .collect();
                PreparedInput::new_for(xv, true)
            })
            .collect();
        let mut batch_out = vec![0.0f32; t * od];
        w_t4.matmul(&xs, &mut batch_out);
        for j in 0..t {
            let mut single_out = vec![0.0f32; od];
            w_t4.matmul_single(xs[j].as_ref(), &mut single_out);
            for r in 0..od {
                let a = batch_out[j * od + r];
                let b = single_out[r];
                assert!(
                    (a - b).abs() <= 1e-4 * (1.0 + b.abs()),
                    "batch5 matmul mismatch at j={j} r={r}: batch={a} single={b}"
                );
            }
        }
    }

    #[test]
    fn test_q4_matmul_zero_alloc_direct_write_parity() {
        for &in_dim in &[128usize, 512] {
            for &out_dim in &[17usize, 64, 131] {
                let mut bf16 = Vec::with_capacity(out_dim * in_dim * 2);
                for r in 0..out_dim {
                    for c in 0..in_dim {
                        let v = ((((r * 31 + c * 17) % 101) as f32) - 50.0) * 0.02;
                        let bits = (v.to_bits() >> 16) as u16;
                        bf16.extend_from_slice(&bits.to_le_bytes());
                    }
                }
                let mut w = HostWeight::from_bf16(&bf16, out_dim, in_dim, true);
                w.repack_q4_4row_tiles();
                for &t in &[1usize, 2, 3, 4, 5, 7, 13, 63, 64, 65, 70] {
                    let xs: Vec<PreparedInput> = (0..t)
                        .map(|j| {
                            let xv: Vec<f32> = (0..in_dim)
                                .map(|c| ((((j * 19 + c * 11) % 67) as f32) - 33.0) * 0.03)
                                .collect();
                            PreparedInput::new_for(xv, true)
                        })
                        .collect();
                    let mut out = vec![0.0f32; t * out_dim];
                    w.matmul(&xs, &mut out);
                    let mut max_err = 0.0f32;
                    for j in 0..t {
                        for r in 0..out_dim {
                            let ref_v = w.dot_row(r, xs[j].as_ref());
                            let err = (out[j * out_dim + r] - ref_v).abs();
                            if err > max_err {
                                max_err = err;
                            }
                        }
                    }
                    assert!(
                        max_err < 1e-4,
                        "matmul parity failed for in_dim={in_dim} out_dim={out_dim} t={t}: max_err={max_err}"
                    );
                }
            }
        }

        // Verify t == 0 and od == 0 early-return guards: no panic on empty out and sentinel untouched.
        let w_nonempty = HostWeight::from_bf16(&vec![0u8; 8 * 128 * 2], 8, 128, true);
        let mut empty_out: Vec<f32> = Vec::new();
        w_nonempty.matmul(&[], &mut empty_out);
        let mut sentinel = [123.456f32; 8];
        w_nonempty.matmul(&[], &mut sentinel[..0]);
        assert!(
            sentinel.iter().all(|&v| v == 123.456f32),
            "t == 0 matmul must leave sentinel output untouched"
        );

        let w_zero_od = HostWeight::from_bf16(&[], 0, 128, true);
        let x_one = vec![PreparedInput::new_for(vec![0.25f32; 128], true)];
        w_zero_od.matmul(&x_one, &mut empty_out);
        w_zero_od.matmul(&x_one, &mut sentinel[..0]);
        assert!(
            sentinel.iter().all(|&v| v == 123.456f32),
            "od == 0 matmul must leave sentinel output untouched"
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_aarch64_4x4_tiled_parity() {
        if !has_aarch64_dotprod() {
            return;
        }
        let out_dim = 16usize;
        let in_dim = 256usize;
        let mut bf16 = Vec::with_capacity(out_dim * in_dim * 2);
        for r in 0..out_dim {
            for c in 0..in_dim {
                let v = ((((r * 19 + c * 13) % 73) as f32) - 36.0) * 0.03;
                let bits = (v.to_bits() >> 16) as u16;
                bf16.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let w_row = HostWeight::from_bf16(&bf16, out_dim, in_dim, true);
        let mut w_tiled = HostWeight::from_bf16(&bf16, out_dim, in_dim, true);
        w_tiled.repack_q4_4row_tiles();
        let (HostWeight::Q4(m_row), HostWeight::Q4(m_tiled)) = (&w_row, &w_tiled) else {
            panic!("expected Q4Matrix");
        };
        assert!(m_tiled.tiled_4row);

        let xs: [PreparedInput; 4] = std::array::from_fn(|j| {
            let xv: Vec<f32> = (0..in_dim)
                .map(|c| ((((j * 17 + c * 11) % 61) as f32) - 30.0) * 0.04)
                .collect();
            PreparedInput::new_for(xv, true)
        });
        let xrefs = [
            xs[0].as_ref(),
            xs[1].as_ref(),
            xs[2].as_ref(),
            xs[3].as_ref(),
        ];
        for r0 in (0..out_dim).step_by(4) {
            let mut got4x4 = [[0.0f32; 4]; 4];
            unsafe {
                dot_q4_g64_aarch64_dotprod_4x4_tiled(
                    q4_view(m_tiled),
                    r0,
                    xrefs.map(q8_view),
                    &mut got4x4,
                )
            };
            for tok in 0..4 {
                let mut got4 = [0.0f32; 4];
                unsafe {
                    dot_q4_g64_aarch64_dotprod_4rows_tiled(
                        q4_view(m_tiled),
                        r0,
                        q8_view(xrefs[tok]),
                        &mut got4,
                    )
                };
                for k in 0..4 {
                    let r = r0 + k;
                    let ref_v = unsafe {
                        dot_q4_g64_aarch64_dotprod(
                            q4_view(m_row),
                            r,
                            xrefs[tok].q8_eo,
                            xrefs[tok].q8_scales,
                        )
                    };
                    let tiled_single = unsafe {
                        dot_q4_g64_aarch64_dotprod(
                            q4_view(m_tiled),
                            r,
                            xrefs[tok].q8_eo,
                            xrefs[tok].q8_scales,
                        )
                    };
                    assert!(
                        (tiled_single - ref_v).abs() <= 1e-6,
                        "aarch64 tiled 1-row mismatch r={r} tok={tok}: got={tiled_single} ref={ref_v}"
                    );
                    assert!(
                        (got4x4[k][tok] - ref_v).abs() < 1e-4,
                        "aarch64 4x4 mismatch r={r} tok={tok}: got={} ref={ref_v}",
                        got4x4[k][tok]
                    );
                    assert!(
                        (got4[k] - ref_v).abs() < 1e-4,
                        "aarch64 4rows mismatch r={r} tok={tok}: got={} ref={ref_v}",
                        got4[k]
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_dot_q4_16rows_avx512_vnni_parity_and_tails() {
        if !has_avx512_vnni() {
            return;
        }
        for &(out_dim, in_dim) in &[
            (16usize, 64usize),
            (17, 128),
            (31, 128),
            (32, 256),
            (127, 256),
        ] {
            let mut bf16 = Vec::with_capacity(out_dim * in_dim * 2);
            for r in 0..out_dim {
                for c in 0..in_dim {
                    let v = ((((r * 23 + c * 11) % 83) as f32) - 41.0) * 0.03;
                    let bits = (v.to_bits() >> 16) as u16;
                    bf16.extend_from_slice(&bits.to_le_bytes());
                }
            }
            let w_row = HostWeight::from_bf16(&bf16, out_dim, in_dim, true);
            let mut w_t16 = HostWeight::from_bf16(&bf16, out_dim, in_dim, true);
            let (HostWeight::Q4(m_row), HostWeight::Q4(m_t16)) = (&w_row, &mut w_t16) else {
                panic!("expected Q4Matrix");
            };
            m_t16.repack_16row_tiles();
            assert!(m_t16.tiled_16row);
            let xv: Vec<f32> = (0..in_dim)
                .map(|c| ((((c * 17 + 5) % 59) as f32) - 29.0) * 0.04)
                .collect();
            let prep = PreparedInput::new_for(xv, true);
            let xr = prep.as_ref();
            let full16 = out_dim & !15;
            for r0 in (0..full16).step_by(16) {
                let mut got16 = [0.0f32; 16];
                // SAFETY: AVX-512 VNNI checked above, `m_t16.tiled_16row`, `r0 % 16 == 0`.
                unsafe { dot_q4_16rows_avx512_vnni(q4_view(m_t16), r0, q8_view(xr), &mut got16) };
                for (k, &got) in got16.iter().enumerate() {
                    let r = r0 + k;
                    // SAFETY: AVX-512 VNNI checked above, valid bounds.
                    let ref_v = unsafe {
                        dot_q4_g64_vnni(q4_view(m_row), r, xr.q8_eo, xr.q8_scales, xr.q8_bias)
                    };
                    assert!(
                        (got - ref_v).abs() < 1e-4,
                        "vnni 16-row mismatch ({out_dim}x{in_dim}) r={r}: got={got} ref={ref_v}"
                    );
                }
            }
            let mut chunk_out = vec![0.0f32; out_dim];
            w_t16.dot_chunk_1(0, xr, &mut chunk_out);
            for (r, &got) in chunk_out.iter().enumerate() {
                // SAFETY: AVX-512 VNNI checked above, valid bounds.
                let ref_v = unsafe {
                    dot_q4_g64_vnni(q4_view(m_row), r, xr.q8_eo, xr.q8_scales, xr.q8_bias)
                };
                if selected_cpu_tier() != CpuSimdTier::Scalar {
                    assert!(
                        (got - ref_v).abs() < 1e-4,
                        "dot_chunk_1 mismatch ({out_dim}x{in_dim}) r={r}: got={got} ref={ref_v}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_rope_yarn_f64_precision_long_context() {
        let head_dim = 64usize;
        let theta = 10_000.0f32;
        let factor = 4.0f64;
        let alpha = 4.0f64;
        let beta = 24.0f64;
        let attn_factor = 1.1f64;
        let rope = Rope::new_with_scaling(
            head_dim,
            head_dim,
            theta,
            RopeScaling::Yarn {
                factor,
                alpha,
                beta,
                attn_factor,
            },
        );
        let half = head_dim / 2;
        let mut sc = vec![(0.0f32, 0.0f32); half];
        for &pos in &[0usize, 1024, 32_768, 65_536, 131_072] {
            rope.compute_sc(pos, &mut sc);
            for (i, &(s, c)) in sc.iter().enumerate() {
                let base = 1.0f64 / (theta as f64).powf((2.0 * i as f64) / head_dim as f64);
                let gamma = ((i as f64 - alpha) / (beta - alpha)).clamp(0.0, 1.0);
                let f = (1.0 - gamma) * (base / factor) + gamma * base;
                let (ref_s, ref_c) = (pos as f64 * f).sin_cos();
                let exp_s = (ref_s * attn_factor) as f32;
                let exp_c = (ref_c * attn_factor) as f32;
                assert!(
                    (s - exp_s).abs() < 1e-6 && (c - exp_c).abs() < 1e-6,
                    "YaRN mismatch pos={pos} i={i}: got=({s},{c}) exp=({exp_s},{exp_c})"
                );
            }
        }
    }

    #[test]
    fn test_cpu_scratch_arena_tiers_and_zeroize() {
        let mut arena = CpuScratchArena::new(64, 128, 256);
        assert_eq!(arena.total_bytes(), 448);
        {
            let p = arena.planned_f32_slice(0, 16);
            p[0] = 3.25;
            p[15] = -7.5;
        }
        {
            let t = arena.alloc_temp_f32(16).expect("temp alloc");
            for v in t.iter_mut() {
                *v = 42.0;
            }
        }
        assert!(arena.alloc_temp_f32(1024).is_none());
        arena.zeroize_temp();
        assert!(arena.buf[arena.planned_end..].iter().all(|&b| b == 0));
        // Planned slice survived temp wipe.
        let p = arena.planned_f32_slice(0, 16);
        assert_eq!(p[0], 3.25);
        assert_eq!(p[15], -7.5);
        arena.reset_temp();
        assert!(arena.alloc_temp_f32(16).is_some());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_fast_exp_ps_avx2_and_tiled_attn_parity() {
        if !has_avx2_fma() {
            return;
        }
        use std::arch::x86_64::*;

        // 1. Validate fast_exp_ps_avx2 accuracy and boundary/non-finite handling.
        let mut samples = Vec::new();
        for i in 0..=800 {
            samples.push(-0.1 * (i as f32));
        }
        samples.extend_from_slice(&[
            -100.0,
            -88.0,
            -87.3,
            -1e-6,
            0.0,
            0.5,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ]);
        while samples.len() % 8 != 0 {
            samples.push(-1.0);
        }
        let mut max_rel_err = 0.0f32;
        let (chunks, remainder) = samples.as_chunks::<8>();
        assert!(remainder.is_empty());
        for chunk in chunks {
            let mut got = [0.0f32; 8];
            unsafe {
                let vx = _mm256_loadu_ps(chunk.as_ptr());
                let vr = fast_exp_softmax_ps_avx2(vx);
                _mm256_storeu_ps(got.as_mut_ptr(), vr);
            }
            for (&x, &y) in chunk.iter().zip(got.iter()) {
                if x.is_nan() || x.is_infinite() || x <= -88.0 {
                    assert_eq!(y, 0.0, "expected exact 0.0 for x={x}, got {y}");
                } else if x > 0.0 {
                    assert_eq!(
                        y, 1.0,
                        "expected exact 1.0 for finite positive x={x}, got {y}"
                    );
                } else {
                    assert!(y.is_finite() && y >= 0.0, "non-finite exp for x={x}: {y}");
                    if x >= -80.0 {
                        let expected = x.exp();
                        let rel = (y - expected).abs() / expected.max(1e-30);
                        if rel > max_rel_err {
                            max_rel_err = rel;
                        }
                    }
                }
            }
        }
        assert!(
            max_rel_err < 5e-6,
            "fast_exp_ps_avx2 max_rel_err={max_rel_err} exceeded 5e-6"
        );

        // 2. Validate tiled attn_gqa_group_avx2 against scalar online softmax reference.
        for &hd in &[5usize, 12, 64, 128] {
            let scale = 1.0 / (hd as f32).sqrt();
            for &group in &[1usize, 4, 7, 8] {
                for &seq in &[1usize, 7, 16, 17, 33, 128] {
                    for &attn_softcap in &[0.0f32, 30.0] {
                        let q_grp: Vec<f32> = (0..group * hd)
                            .map(|i| (((i * 17) % 41) as f32 - 20.0) * 0.05)
                            .collect();
                        let kcol: Vec<u16> = (0..seq * hd)
                            .map(|i| {
                                let v = (((i * 13 + 5) % 37) as f32 - 18.0) * 0.05;
                                (v.to_bits() >> 16) as u16
                            })
                            .collect();
                        let vcol: Vec<u16> = (0..seq * hd)
                            .map(|i| {
                                let v = (((i * 19 + 3) % 43) as f32 - 21.0) * 0.04;
                                (v.to_bits() >> 16) as u16
                            })
                            .collect();

                        let mut got = vec![0.0f32; group * hd];
                        unsafe {
                            attn_gqa_group_avx2(
                                &q_grp,
                                group,
                                &kcol,
                                &vcol,
                                hd,
                                seq,
                                scale,
                                attn_softcap,
                                &mut got,
                            );
                        }

                        // Scalar reference.
                        let mut expected = vec![0.0f32; group * hd];
                        for gi in 0..group {
                            let qh = &q_grp[gi * hd..(gi + 1) * hd];
                            let out_h = &mut expected[gi * hd..(gi + 1) * hd];
                            let mut max_s = f32::NEG_INFINITY;
                            let mut sum_e = 0.0f32;
                            for p in 0..seq {
                                let kh = &kcol[p * hd..(p + 1) * hd];
                                let vh = &vcol[p * hd..(p + 1) * hd];
                                let mut s = 0.0f32;
                                for d in 0..hd {
                                    let kf = f32::from_bits((kh[d] as u32) << 16);
                                    s += qh[d] * kf;
                                }
                                s *= scale;
                                if attn_softcap > 0.0 {
                                    s = softcap(s, attn_softcap);
                                }
                                if let Some((corr, w)) =
                                    online_softmax_step(s, &mut max_s, &mut sum_e)
                                {
                                    for d in 0..hd {
                                        let vf = f32::from_bits((vh[d] as u32) << 16);
                                        out_h[d] = out_h[d] * corr + w * vf;
                                    }
                                }
                            }
                            let inv = 1.0 / sum_e.max(1e-12);
                            for o in out_h.iter_mut() {
                                *o *= inv;
                            }
                        }

                        let mut max_err = 0.0f32;
                        for (&a, &b) in got.iter().zip(expected.iter()) {
                            let err = (a - b).abs();
                            if err > max_err {
                                max_err = err;
                            }
                        }
                        assert!(
                            max_err < 1e-5,
                            "tiled attn mismatch hd={hd} group={group} seq={seq} softcap={attn_softcap}: max_err={max_err}"
                        );
                    }
                }
            }
        }

        // 3. Mixed per-head finite/non-finite tile safety: head 0 has all NaN scores, head 1 finite.
        let hd = 64usize;
        let group = 2usize;
        let seq = 20usize;
        let mut q_grp = vec![0.1f32; group * hd];
        q_grp[0] = f32::NAN;
        let kcol: Vec<u16> = vec![(0.25f32.to_bits() >> 16) as u16; seq * hd];
        let vcol: Vec<u16> = vec![(0.5f32.to_bits() >> 16) as u16; seq * hd];
        let mut out_mixed = vec![0.0f32; group * hd];
        unsafe {
            attn_gqa_group_avx2(
                &q_grp,
                group,
                &kcol,
                &vcol,
                hd,
                seq,
                1.0 / 8.0,
                0.0,
                &mut out_mixed,
            );
        }
        assert!(
            out_mixed[..hd].iter().all(|&v| v == 0.0),
            "head 0 with all-NaN scores must stay 0.0"
        );
        assert!(
            out_mixed[hd..].iter().all(|&v| (v - 0.5).abs() < 1e-5),
            "head 1 with finite scores must remain accurate"
        );

        // 4. Mixed finite + NaN tokens within the same head and same BC=16 tile.
        let hd_mix = 12usize;
        let group_mix = 2usize;
        let seq_mix = 20usize;
        let q_mix: Vec<f32> = (0..group_mix * hd_mix)
            .map(|i| (((i * 7 + 2) % 23) as f32 - 11.0) * 0.08)
            .collect();
        let mut k_mix: Vec<u16> = (0..seq_mix * hd_mix)
            .map(|i| {
                let v = (((i * 11 + 3) % 29) as f32 - 14.0) * 0.06;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        // Inject BF16 quiet NaN into tokens 3 and 11 (same first BC=16 tile) and token 17 (second tile).
        for &bad_p in &[3usize, 11, 17] {
            k_mix[bad_p * hd_mix] = 0x7fc0u16;
        }
        let v_mix: Vec<u16> = (0..seq_mix * hd_mix)
            .map(|i| {
                let v = (((i * 17 + 5) % 31) as f32 - 15.0) * 0.05;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let scale_mix = 1.0 / (hd_mix as f32).sqrt();
        let mut got_mix = vec![0.0f32; group_mix * hd_mix];
        unsafe {
            attn_gqa_group_avx2(
                &q_mix,
                group_mix,
                &k_mix,
                &v_mix,
                hd_mix,
                seq_mix,
                scale_mix,
                0.0,
                &mut got_mix,
            );
        }
        let mut exp_mix = vec![0.0f32; group_mix * hd_mix];
        for gi in 0..group_mix {
            let qh = &q_mix[gi * hd_mix..(gi + 1) * hd_mix];
            let out_h = &mut exp_mix[gi * hd_mix..(gi + 1) * hd_mix];
            let mut max_s = f32::NEG_INFINITY;
            let mut sum_e = 0.0f32;
            for p in 0..seq_mix {
                let kh = &k_mix[p * hd_mix..(p + 1) * hd_mix];
                let vh = &v_mix[p * hd_mix..(p + 1) * hd_mix];
                let mut s = 0.0f32;
                for d in 0..hd_mix {
                    let kf = f32::from_bits((kh[d] as u32) << 16);
                    s += qh[d] * kf;
                }
                s *= scale_mix;
                if let Some((corr, w)) = online_softmax_step(s, &mut max_s, &mut sum_e) {
                    for d in 0..hd_mix {
                        let vf = f32::from_bits((vh[d] as u32) << 16);
                        out_h[d] = out_h[d] * corr + w * vf;
                    }
                }
            }
            let inv = 1.0 / sum_e.max(1e-12);
            for o in out_h.iter_mut() {
                *o *= inv;
            }
        }
        assert!(
            got_mix.iter().all(|v| v.is_finite()),
            "mixed finite+NaN tile output must stay finite"
        );
        let max_err_mix = got_mix
            .iter()
            .zip(exp_mix.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_mix < 1e-5,
            "mixed finite+NaN tile parity failed: max_err={max_err_mix}"
        );
    }
}

/// Applies one online-softmax step; returns `(old_scale, new_weight)` when `s` is finite.
#[inline(always)]
fn online_softmax_step(s: f32, max_s: &mut f32, sum_exp: &mut f32) -> Option<(f32, f32)> {
    if !s.is_finite() {
        return None;
    }
    if s > *max_s {
        let corr = if max_s.is_finite() {
            (*max_s - s).exp()
        } else {
            0.0
        };
        *sum_exp = *sum_exp * corr + 1.0;
        *max_s = s;
        Some((corr, 1.0))
    } else {
        let w = (s - *max_s).exp();
        *sum_exp += w;
        Some((1.0, w))
    }
}

impl CpuLayer {
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn append_and_attend_turbo(
        &mut self,
        k: &[f32],
        v: &[f32],
        q_ref: &[f32],
        attn: &mut [f32],
        start_pos: usize,
        t: usize,
        cfg: &CpuModelConfig,
        n_h: usize,
        n_kv: usize,
        hd: usize,
        padded_hd: usize,
        scale: f32,
        attn_softcap: f32,
    ) {
        let kvd = cfg.kv_dim;
        let qd = cfg.q_dim;
        let turbo_seed = self.turbo_seed;
        let turbo_mode = self.turbo_mode;
        self.truncate_turbo(start_pos, n_kv, padded_hd);
        let use_block32 =
            turbo_mode != crate::kv_turbo::TurboQuantMode::I8 && padded_hd.is_multiple_of(32);
        let use_qjl = matches!(turbo_mode, crate::kv_turbo::TurboQuantMode::Turbo4Qjl);
        if self.k_turbo.capacity() == 0 && !use_block32 {
            let init_seq = cfg.max_seq.min(256);
            self.k_turbo.reserve(init_seq * n_kv * padded_hd);
            self.v_turbo.reserve(init_seq * n_kv * padded_hd);
            self.k_turbo_scale.reserve(init_seq * n_kv);
            self.v_turbo_scale.reserve(init_seq * n_kv);
        }
        let mut stack_rot = [0.0f32; 256];
        let mut heap_rot = if padded_hd > 256 {
            vec![0.0f32; padded_hd]
        } else {
            Vec::new()
        };
        let rot_buf: &mut [f32] = if padded_hd <= 256 {
            &mut stack_rot[..padded_hd]
        } else {
            &mut heap_rot
        };
        for j in 0..t {
            for kv_h in 0..n_kv {
                let k_head = &k[j * kvd + kv_h * hd..j * kvd + (kv_h + 1) * hd];
                crate::kv_turbo::turbo_rotate_into(k_head, turbo_seed, rot_buf);
                if use_block32 {
                    for tile in rot_buf.as_chunks::<32>().0 {
                        self.k_turbo_blocks
                            .push(crate::kv_turbo::TurboBlock32::pack(
                                tile, use_qjl, turbo_seed,
                            ));
                    }
                } else {
                    let sk = crate::kv_turbo::quantize_rotated_i8_into(rot_buf, &mut self.k_turbo);
                    self.k_turbo_scale.push(sk);
                }

                let v_head = &v[j * kvd + kv_h * hd..j * kvd + (kv_h + 1) * hd];
                crate::kv_turbo::turbo_rotate_into(v_head, turbo_seed, rot_buf);
                if use_block32 {
                    for tile in rot_buf.as_chunks::<32>().0 {
                        self.v_turbo_blocks
                            .push(crate::kv_turbo::TurboBlock32::pack(tile, false, turbo_seed));
                    }
                } else {
                    let sv = crate::kv_turbo::quantize_rotated_i8_into(rot_buf, &mut self.v_turbo);
                    self.v_turbo_scale.push(sv);
                }
            }
        }
        if self.zdr_strict {
            oktin_protocol::zeroize_f32(rot_buf);
        }

        let (kt, ks, vt, vs, kb, vb) = (
            &self.k_turbo,
            &self.k_turbo_scale,
            &self.v_turbo,
            &self.v_turbo_scale,
            &self.k_turbo_blocks,
            &self.v_turbo_blocks,
        );
        let tiles_per_head = padded_hd / 32;
        run_in_cpu_pool(|| {
            attn.par_chunks_mut(hd)
                .enumerate()
                .for_each(|(idx, out_h)| {
                    let j = idx / n_h;
                    let head = idx % n_h;
                    let kv_h = (head * n_kv) / n_h;
                    let seq = if cfg.is_causal {
                        start_pos + j + 1
                    } else {
                        start_pos + t
                    };
                    let qh = &q_ref[j * qd + head * hd..j * qd + (head + 1) * hd];
                    let mut rq_stack = [0.0f32; 256];
                    let mut acc_stack = [0.0f32; 256];
                    let mut scr_stack = [0.0f32; 256];
                    let mut rq_heap;
                    let mut acc_heap;
                    let mut scr_heap;
                    let (rq, acc, scr): (&mut [f32], &mut [f32], &mut [f32]) = if padded_hd <= 256 {
                        (
                            &mut rq_stack[..padded_hd],
                            &mut acc_stack[..padded_hd],
                            &mut scr_stack[..padded_hd],
                        )
                    } else {
                        rq_heap = vec![0.0f32; padded_hd];
                        acc_heap = vec![0.0f32; padded_hd];
                        scr_heap = vec![0.0f32; padded_hd];
                        (&mut rq_heap, &mut acc_heap, &mut scr_heap)
                    };
                    crate::kv_turbo::turbo_rotate_into(qh, turbo_seed, rq);
                    let mut max_s = f32::NEG_INFINITY;
                    let mut sum_exp = 0.0f32;
                    for p in 0..seq {
                        let h_idx = p * n_kv + kv_h;
                        let s = if use_block32 {
                            let base = h_idx * tiles_per_head;
                            let mut dot = 0.0f32;
                            for ti in 0..tiles_per_head {
                                let q_tile: [f32; 32] =
                                    rq[ti * 32..(ti + 1) * 32].try_into().unwrap();
                                dot += kb[base + ti].dot_rotated(&q_tile, turbo_seed);
                            }
                            dot * scale
                        } else {
                            let kh = &kt[h_idx * padded_hd..(h_idx + 1) * padded_hd];
                            rq.iter()
                                .zip(kh)
                                .map(|(&a, &b)| a * (b as f32))
                                .sum::<f32>()
                                * ks[h_idx]
                                * scale
                        };
                        let s = if attn_softcap > 0.0 {
                            softcap(s, attn_softcap)
                        } else {
                            s
                        };
                        if let Some((corr, w)) = online_softmax_step(s, &mut max_s, &mut sum_exp) {
                            if use_block32 {
                                let base = h_idx * tiles_per_head;
                                let mut v_tile = [0.0f32; 32];
                                for ti in 0..tiles_per_head {
                                    vb[base + ti].unpack(&mut v_tile);
                                    for (o, &vv) in
                                        acc[ti * 32..(ti + 1) * 32].iter_mut().zip(&v_tile)
                                    {
                                        *o = *o * corr + w * vv;
                                    }
                                }
                            } else {
                                let vh = &vt[h_idx * padded_hd..(h_idx + 1) * padded_hd];
                                let ws = w * vs[h_idx];
                                for (o, &vb_i) in acc.iter_mut().zip(vh) {
                                    *o = *o * corr + ws * (vb_i as f32);
                                }
                            }
                        }
                    }
                    let inv = 1.0 / sum_exp.max(1e-12);
                    for o in acc.iter_mut() {
                        *o *= inv;
                    }
                    crate::kv_turbo::turbo_unrotate_into(acc, hd, turbo_seed, scr, out_h);
                    if self.zdr_strict {
                        oktin_protocol::zeroize_f32(rq);
                        oktin_protocol::zeroize_f32(acc);
                        oktin_protocol::zeroize_f32(scr);
                    }
                });
        });
    }
}

/// Applies the same CTRL-style repetition penalty as the CUDA kernel using a reusable buffer.
pub fn apply_repetition_penalty_with_scratch(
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
pub use cpu_resident::{CpuResidentEngine, advise_layer_slice_willneed, index_tensors_by_layer};

/// Computes an AVX2 procedural `mul1` (`0x83DC_D12D`) `int8×int8` dot product over a `16×16`
/// tile matching `oktin_quant::trellis_mul1::mul1_decode_tile_16x16` and CUDA `__dp4a`.
///
/// # Safety
/// Caller must guarantee the CPU supports AVX2.
#[cfg(all(feature = "trellis-mul1", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn dot_mul1_tile_16x16_avx2(
    states: &[u32; 64],
    scale: f32,
    q_act: &[i8; 256],
    act_scale: f32,
) -> f32 {
    use oktin_quant::trellis_mul1::MUL1_HASH_CONST;
    use std::arch::x86_64::*;

    let hash_v = _mm256_set1_epi32(MUL1_HASH_CONST as i32);
    let mut acc_v = _mm256_setzero_si256();
    let mut g = 0usize;
    while g < 64 {
        // SAFETY: `g` runs in steps of 8 up to 64, strictly within `states` (64 u32) and `q_act` (256 i8).
        let st = unsafe { _mm256_loadu_si256(states.as_ptr().add(g) as *const __m256i) };
        let w = _mm256_mullo_epi32(st, hash_v);
        let a = unsafe { _mm256_loadu_si256(q_act.as_ptr().add(g * 4) as *const __m256i) };

        // Sign-extend each of the 4 packed bytes in every 32-bit lane and accumulate into i32.
        let w0 = _mm256_srai_epi32(_mm256_slli_epi32(w, 24), 24);
        let a0 = _mm256_srai_epi32(_mm256_slli_epi32(a, 24), 24);
        let w1 = _mm256_srai_epi32(_mm256_slli_epi32(w, 16), 24);
        let a1 = _mm256_srai_epi32(_mm256_slli_epi32(a, 16), 24);
        let w2 = _mm256_srai_epi32(_mm256_slli_epi32(w, 8), 24);
        let a2 = _mm256_srai_epi32(_mm256_slli_epi32(a, 8), 24);
        let w3 = _mm256_srai_epi32(w, 24);
        let a3 = _mm256_srai_epi32(a, 24);

        acc_v = _mm256_add_epi32(acc_v, _mm256_mullo_epi32(w0, a0));
        acc_v = _mm256_add_epi32(acc_v, _mm256_mullo_epi32(w1, a1));
        acc_v = _mm256_add_epi32(acc_v, _mm256_mullo_epi32(w2, a2));
        acc_v = _mm256_add_epi32(acc_v, _mm256_mullo_epi32(w3, a3));
        g += 8;
    }

    let mut lanes = [0i32; 8];
    // SAFETY: `lanes` is a 32-byte aligned/unaligned stack buffer of 8 `i32`s.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc_v) };
    let sum: i32 = lanes.iter().copied().sum();
    (sum as f32) * (scale / 127.0) * act_scale
}

/// Scalar fallback `mul1` `16×16` tile dot product against quantized `int8` activations.
#[cfg(feature = "trellis-mul1")]
#[inline]
pub fn dot_mul1_tile_16x16_scalar(
    states: &[u32; 64],
    scale: f32,
    q_act: &[i8; 256],
    act_scale: f32,
) -> f32 {
    let sum = oktin_quant::trellis_mul1::mul1_dot_tile_16x16_q8_i32(states, q_act);
    (sum as f32) * (scale / 127.0) * act_scale
}

/// Runtime-dispatched `mul1` `16×16` tile dot product (AVX2 when available, else scalar).
#[cfg(feature = "trellis-mul1")]
#[inline]
pub fn dot_mul1_tile_16x16(
    states: &[u32; 64],
    scale: f32,
    q_act: &[i8; 256],
    act_scale: f32,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            return unsafe { dot_mul1_tile_16x16_avx2(states, scale, q_act, act_scale) };
        }
    }
    dot_mul1_tile_16x16_scalar(states, scale, q_act, act_scale)
}

#[cfg(all(test, feature = "trellis-mul1"))]
mod trellis_mul1_tests {
    use super::*;
    use oktin_quant::trellis_mul1::{mul1_decode_tile_16x16, mul1_encode_tile_16x16};

    #[test]
    fn cpu_mul1_avx2_matches_scalar_and_f32_decode() {
        let mut w = [0.0f32; 256];
        let mut q_act = [0i8; 256];
        for i in 0..256 {
            w[i] = ((i as f32) * 0.19).sin() * 0.75;
            q_act[i] = (((i as f32) * 0.11).cos() * 120.0).round() as i8;
        }
        let act_scale = 0.01f32;
        let (states, scale) = mul1_encode_tile_16x16(&w, 32);

        let scalar = dot_mul1_tile_16x16_scalar(&states, scale, &q_act, act_scale);
        let dispatched = dot_mul1_tile_16x16(&states, scale, &q_act, act_scale);
        assert!((scalar - dispatched).abs() < 1e-6);

        let mut decoded = [0.0f32; 256];
        mul1_decode_tile_16x16(&states, scale, &mut decoded);
        let ref_f32: f32 = decoded
            .iter()
            .zip(q_act.iter())
            .map(|(&dw, &qa)| dw * (qa as f32) * act_scale)
            .sum();
        assert!((dispatched - ref_f32).abs() < 1e-4);
    }
}

#[cfg(test)]
mod qwen4_moe_e2e_tests {
    use super::*;
    use crate::hyper_conn::{HyperConnWeights, init_hyper_streams};
    use crate::linear_attn::{GatedDeltaNetConfig, GatedDeltaNetState};
    use crate::ple::{PleLayer, PleLayerState, build_layer_multipliers, build_ngram_head_tables};

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    fn det_weight(out_dim: usize, in_dim: usize, seed: usize, scale: f32) -> HostWeight {
        let vals: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (((i * 7 + seed * 13) % 11) as f32 - 5.0) * scale)
            .collect();
        HostWeight::from_bf16(&bf16_bytes(&vals), out_dim, in_dim, false)
    }

    fn make_hc(
        hc_count: usize,
        hidden: usize,
        lowrank: usize,
        combine: bool,
        seed: usize,
    ) -> HyperConnWeights {
        let hc_hidden = hc_count * hidden;
        HyperConnWeights {
            hc_count,
            hidden,
            hc_norm: vec![0.02f32; hc_hidden],
            mix_down: det_weight(lowrank, hc_hidden, seed, 0.04),
            mix_up: det_weight(hc_hidden, lowrank, seed + 1, 0.04),
            block_inject: if combine {
                Some(det_weight(hc_count, hc_hidden, seed + 2, 0.05))
            } else {
                None
            },
        }
    }

    fn make_fused_moe(
        num_experts: usize,
        top_k: usize,
        hidden: usize,
        inter_dim: usize,
        seed: usize,
    ) -> CpuMoeBlock {
        let router: Vec<f32> = (0..num_experts * hidden)
            .map(|i| (((i + seed) % 9) as f32 - 4.0) * 0.1)
            .collect();
        CpuMoeBlock {
            router,
            num_experts,
            hidden,
            top_k,
            norm_topk_prob: true,
            experts: Vec::new(),
            fused_gate_up: Some(det_weight(
                num_experts * 2 * inter_dim,
                hidden,
                seed + 3,
                0.05,
            )),
            fused_down: Some(det_weight(num_experts * hidden, inter_dim, seed + 4, 0.05)),
            inter_dim,
            shared_expert: Some(CpuSharedExpert {
                gate_w: det_weight(inter_dim, hidden, seed + 5, 0.05),
                up_w: det_weight(inter_dim, hidden, seed + 6, 0.05),
                down_w: det_weight(hidden, inter_dim, seed + 7, 0.05),
                gate_router: vec![0.1f32; hidden],
            }),
        }
    }

    #[test]
    fn test_qwen4_moe_micro_4layer_e2e_parity() {
        let hidden = 8usize;
        let hc_count = 4usize;
        let hc_hidden = hc_count * hidden;
        let lowrank = 4usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 4usize;
        let rotary_dim = 2usize;
        let inter_dim = 4usize;
        let num_experts = 4usize;
        let top_k = 2usize;
        let eos = 248_044u32;

        let cfg = CpuModelConfig {
            hidden,
            q_dim: num_heads * head_dim,
            kv_dim: num_kv_heads * head_dim,
            inter_dim,
            vocab: 64,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rms_eps: 1e-6,
            rope_theta: 10_000_000.0,
            max_seq: 32,
            rmsnorm_unit_offset: true,
            scale_embeddings: false,
            use_gelu_tanh: false,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            is_moe: true,
            is_causal: true,
            is_encoder_post_ln: false,
            rope_scaling: RopeScaling::None,
            hc_count,
            hc_lowrank: lowrank,
            norm_topk_prob: true,
            indexer_budget: 4,
            indexer_compress_ratio: 2,
            output_gate_sigmoid: true,
        };
        let rope = Rope::new_partial(head_dim, rotary_dim, cfg.rope_theta);

        // PLE table for layer 1
        let ngram_size = 3usize;
        let heads_per_ngram = 2usize;
        let ngram_heads = (ngram_size - 1) * heads_per_ngram;
        let ple_head_dim = 2usize;
        let ple_embed_dim = ngram_heads * ple_head_dim;
        let mults = build_layer_multipliers(64, ngram_size, 0, 7);
        let (sizes, offsets) = build_ngram_head_tables(16, 0, ngram_heads);
        let total_ple_rows = (*offsets.last().unwrap() + *sizes.last().unwrap()) as usize;
        let mut ple_table = Vec::with_capacity(total_ple_rows * ple_head_dim * 2);
        for r in 0..total_ple_rows {
            for d in 0..ple_head_dim {
                let v = (((r + d) % 7) as f32 - 3.0) * 0.1;
                let bits = (v.to_bits() >> 16) as u16;
                ple_table.extend_from_slice(&bits.to_le_bytes());
            }
        }

        let build_layers = || -> Vec<CpuLayer> {
            let empty_w = || HostWeight::Bf16 {
                data: Vec::new(),
                out_dim: 0,
                in_dim: 0,
            };
            let mut layers = Vec::with_capacity(4);
            for l in 0..4usize {
                let is_full = l == 3;
                let linear_attn = if is_full {
                    None
                } else {
                    let gdn_cfg = GatedDeltaNetConfig {
                        num_heads: 2,
                        head_dim: 4,
                        conv_kernel: 4,
                        rms_eps: 1e-6,
                    };
                    let conv_dim = gdn_cfg.conv_dim();
                    let qkv_dim = gdn_cfg.qkv_dim();
                    Some(CpuLinearAttn {
                        in_proj_qkv: det_weight(conv_dim, hidden, 100 + l, 0.05),
                        in_proj_a: Some(det_weight(gdn_cfg.num_heads, hidden, 110 + l, 0.05)),
                        in_proj_b: Some(det_weight(gdn_cfg.num_heads, hidden, 120 + l, 0.05)),
                        conv1d_w: vec![0.1f32; conv_dim * gdn_cfg.conv_kernel],
                        conv1d_b: None,
                        out_proj: det_weight(hidden, qkv_dim, 130 + l, 0.05),
                        a_log: vec![-1.0f32; gdn_cfg.num_heads],
                        dt_bias: vec![0.5f32; gdn_cfg.num_heads],
                        state: GatedDeltaNetState::new(gdn_cfg),
                        snapshot: None,
                        gdn_radix: oktin_kv::radix::RadixPrefixTree::new(),
                        allow_prefix_cache: false,
                    })
                };
                let ple = if l == 1 {
                    Some(PleLayer {
                        layer_idx: 1,
                        hidden,
                        hc_count,
                        ple_embed_dim,
                        ngram_size,
                        heads_per_ngram,
                        conv_kernel_size: 4,
                        conv_dilation: 3,
                        layer_multipliers: mults.clone(),
                        head_vocab_sizes: sizes.clone(),
                        head_offsets: offsets.clone(),
                        key_proj: det_weight(hc_hidden, ple_embed_dim, 200, 0.05),
                        value_proj: det_weight(hidden, ple_embed_dim, 201, 0.05),
                        norm_key: vec![0.01f32; hc_hidden],
                        norm_query: vec![0.01f32; hc_hidden],
                        norm_conv: vec![0.01f32; hc_hidden],
                        conv1d_w: vec![0.05f32; hc_hidden * 4],
                        state: PleLayerState::new(hc_hidden, 4, 3, eos),
                    })
                } else {
                    None
                };
                let qsa_indexer = if is_full {
                    Some(QsaIndexerWeights {
                        index_qk_proj: det_weight((2 + 1) * 4, hidden, 300, 0.05),
                        q_layernorm: vec![0.01f32; 4],
                        k_layernorm: vec![0.01f32; 4],
                        n_heads: 2,
                        kv_heads: 1,
                        head_dim: 4,
                        budget: cfg.indexer_budget,
                        compress_ratio: cfg.indexer_compress_ratio,
                    })
                } else {
                    None
                };
                let qsa_state = qsa_indexer.as_ref().map(|_| QsaIndexerState::default());
                layers.push(CpuLayer {
                    in_norm: Vec::new(),
                    in_norm_b: None,
                    q_w: if is_full {
                        det_weight(num_heads * head_dim * 2, hidden, 400, 0.05)
                    } else {
                        empty_w()
                    },
                    q_b: None,
                    q_norm: if is_full {
                        Some(vec![1.02f32; head_dim])
                    } else {
                        None
                    },
                    k_w: if is_full {
                        det_weight(num_kv_heads * head_dim, hidden, 401, 0.05)
                    } else {
                        empty_w()
                    },
                    k_b: None,
                    k_norm: if is_full {
                        Some(vec![1.02f32; head_dim])
                    } else {
                        None
                    },
                    v_w: if is_full {
                        det_weight(num_kv_heads * head_dim, hidden, 402, 0.05)
                    } else {
                        empty_w()
                    },
                    v_b: None,
                    o_w: if is_full {
                        det_weight(hidden, num_heads * head_dim, 403, 0.05)
                    } else {
                        empty_w()
                    },
                    o_b: None,
                    post_norm: Vec::new(),
                    post_norm_b: None,
                    pre_ffn_norm: None,
                    post_ffn_norm: None,
                    gate_w: empty_w(),
                    up_w: empty_w(),
                    up_b: None,
                    down_w: empty_w(),
                    down_b: None,
                    has_gate: true,
                    attn_output_gate: is_full,
                    moe: Some(make_fused_moe(
                        num_experts,
                        top_k,
                        hidden,
                        inter_dim,
                        500 + l * 10,
                    )),
                    linear_attn,
                    attn_hc: Some(make_hc(hc_count, hidden, lowrank, true, 600 + l * 10)),
                    mlp_hc: Some(make_hc(hc_count, hidden, lowrank, true, 700 + l * 10)),
                    ple,
                    qsa_indexer,
                    qsa_state,
                    kv: HeadMajorKv::default(),
                    turbo_seed: 0,
                    turbo_mode: crate::kv_turbo::TurboQuantMode::I8,
                    turbo_n_kv: 0,
                    turbo_padded_hd: 0,
                    zdr_strict: true,
                    k_turbo: Vec::new(),
                    k_turbo_scale: Vec::new(),
                    v_turbo: Vec::new(),
                    v_turbo_scale: Vec::new(),
                    k_turbo_blocks: Vec::new(),
                    v_turbo_blocks: Vec::new(),
                });
            }
            layers
        };

        let mixer = make_hc(hc_count, hidden, lowrank, false, 900);
        // 6 tokens (> indexer_budget=4) so both dense and sparse QSA paths are exercised.
        let tokens = [3u32, 7, 11, 15, 19, 23];
        let embed: Vec<f32> = tokens
            .iter()
            .flat_map(|&tok| (0..hidden).map(move |d| ((tok as usize + d) as f32) * 0.05 - 0.3))
            .collect();

        let ple_lookup = |row: usize| -> Option<&[u8]> {
            let off = row * ple_head_dim * 2;
            ple_table.get(off..off + ple_head_dim * 2)
        };

        // Run A: full 6-token prefill
        let mut layers_a = build_layers();
        let mut hyper_a = init_hyper_streams(&embed, hc_count, hidden);
        for layer in &mut layers_a {
            layer.forward_hyper_tokens(&mut hyper_a, &tokens, 0, &cfg, &rope, None, ple_lookup);
        }
        let (out_a, no_inj) = mixer.pre_block_mix(&hyper_a, cfg.rms_eps);
        assert!(no_inj.is_none());
        assert_eq!(out_a.len(), tokens.len() * hidden);
        assert!(out_a.iter().all(|v| v.is_finite()));

        // Run B: 4-token prefill + 2 single-token decode steps (must match Run A)
        let mut layers_b = build_layers();
        let mut hyper_b1 = init_hyper_streams(&embed[..4 * hidden], hc_count, hidden);
        for layer in &mut layers_b {
            layer.forward_hyper_tokens(
                &mut hyper_b1,
                &tokens[..4],
                0,
                &cfg,
                &rope,
                None,
                ple_lookup,
            );
        }
        let (mut out_b, _) = mixer.pre_block_mix(&hyper_b1, cfg.rms_eps);
        for pos in 4..6 {
            let mut hyper_step =
                init_hyper_streams(&embed[pos * hidden..(pos + 1) * hidden], hc_count, hidden);
            for layer in &mut layers_b {
                layer.forward_hyper_tokens(
                    &mut hyper_step,
                    &tokens[pos..pos + 1],
                    pos,
                    &cfg,
                    &rope,
                    None,
                    ple_lookup,
                );
            }
            let (step_out, _) = mixer.pre_block_mix(&hyper_step, cfg.rms_eps);
            out_b.extend_from_slice(&step_out);
        }

        assert_eq!(out_a.len(), out_b.len());
        for i in 0..out_a.len() {
            assert!(
                (out_a[i] - out_b[i]).abs() < 1e-4,
                "4-layer Qwen4-MoE prefill vs decode mismatch at {i}: {} vs {}",
                out_a[i],
                out_b[i]
            );
        }

        // Verify ZDR strict clear wipes PLE state, QSA indexer state, GDN state, and KV.
        assert!(
            layers_b[1]
                .ple
                .as_ref()
                .unwrap()
                .state
                .conv_state
                .iter()
                .any(|&v| v != 0.0)
        );
        assert!(
            !layers_b[3]
                .qsa_state
                .as_ref()
                .unwrap()
                .compressed_k
                .is_empty()
        );
        for layer in &mut layers_b {
            layer.clear();
        }
        assert!(
            layers_b[1]
                .ple
                .as_ref()
                .unwrap()
                .state
                .conv_state
                .iter()
                .all(|&v| v == 0.0)
        );
        assert_eq!(
            layers_b[1].ple.as_ref().unwrap().state.prev_tokens,
            [eos, eos]
        );
        assert!(
            layers_b[3]
                .qsa_state
                .as_ref()
                .unwrap()
                .compressed_k
                .is_empty()
        );
        assert_eq!(layers_b[3].qsa_state.as_ref().unwrap().total_tokens, 0);
    }

    #[test]
    fn test_qwen4_moe_safetensors_loader_to_cpu_resident_with_ple_and_i64() {
        use oktin_loader::SafeTensorsLoader;

        fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let bits = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }

        fn i64_to_le_bytes(vals: &[i64]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 8);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }

        fn det_bf16_bytes(len: usize, seed: u64, scale: f32) -> Vec<u8> {
            let vals: Vec<f32> = (0..len)
                .map(|i| {
                    let x = ((i as u64)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(seed)
                        >> 33) as f32
                        / (u32::MAX as f32);
                    (x - 0.5) * 2.0 * scale
                })
                .collect();
            f32_to_bf16_bytes(&vals)
        }

        fn write_safetensors(
            path: &std::path::Path,
            tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
        ) {
            let mut header = String::from("{");
            let mut offset = 0usize;
            for (idx, (name, dtype, shape, data)) in tensors.iter().enumerate() {
                if idx > 0 {
                    header.push(',');
                }
                let shape_str = shape
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let end = offset + data.len();
                header.push_str(&format!(
                    "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_str}],\"data_offsets\":[{offset},{end}]}}"
                ));
                offset = end;
            }
            header.push('}');
            let hdr_bytes = header.as_bytes();
            let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + offset);
            file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
            file_bytes.extend_from_slice(hdr_bytes);
            for (_, _, _, data) in tensors {
                file_bytes.extend_from_slice(data);
            }
            std::fs::write(path, &file_bytes).expect("write safetensors");
        }

        let dir = std::env::temp_dir().join(format!(
            "oktin_qwen4_ple_e2e_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let h = 8usize;
        let hc = 2usize;
        let hc_h = hc * h;
        let lr = 4usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 4usize;
        let vocab = 16usize;
        let eos = 15u32;
        let n_exp = 2usize;
        let inter = 8usize;
        let ple_embed_dim = 8usize;
        let ngram_heads = 4usize;
        let head_dim_ple = ple_embed_dim / ngram_heads; // 2

        let cfg_json = format!(
            r#"{{
              "model_type": "qwen4_moe",
              "text_config": {{
                "model_type": "qwen4_moe_text",
                "hidden_size": {h},
                "num_hidden_layers": 1,
                "num_attention_heads": {nh},
                "num_key_value_heads": {nkv},
                "head_dim": {hd},
                "vocab_size": {vocab},
                "eos_token_id": {eos},
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "hc_count": {hc},
                "hc_lowrank": {lr},
                "num_experts": {n_exp},
                "num_experts_per_tok": 1,
                "norm_topk_prob": true,
                "moe_intermediate_size": {inter},
                "shared_expert_intermediate_size": {inter},
                "ple_layer_ids": [1],
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "split_ngram_parts": 2,
                "ple_conv_kernel_size": 4,
                "indexer_budget": 4,
                "indexer_compress_ratio": 2,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": {hd},
                "output_gate_type": "sigmoid",
                "layer_types": ["full_attention"]
              }}
            }}"#
        );
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        let custom_mults = vec![3i64, 7, 11];
        let custom_sizes = vec![3i64, 3, 5, 5];
        let custom_offsets = vec![0i64, 3, 6, 11];

        let build_tensors =
            |ple_scale: f32| -> Vec<(&'static str, &'static str, Vec<usize>, Vec<u8>)> {
                vec![
                    (
                        "model.embed_tokens.weight",
                        "BF16",
                        vec![vocab, h],
                        det_bf16_bytes(vocab * h, 1, 0.2),
                    ),
                    (
                        "lm_head.weight",
                        "BF16",
                        vec![vocab, h],
                        det_bf16_bytes(vocab * h, 2, 0.2),
                    ),
                    (
                        "model.hyper_connection_mixer.hc_norm.weight",
                        "BF16",
                        vec![hc_h],
                        det_bf16_bytes(hc_h, 3, 0.05),
                    ),
                    (
                        "model.hyper_connection_mixer.input_mix_weight_down.weight",
                        "BF16",
                        vec![lr, hc_h],
                        det_bf16_bytes(lr * hc_h, 4, 0.2),
                    ),
                    (
                        "model.hyper_connection_mixer.input_mix_weight_up.weight",
                        "BF16",
                        vec![hc_h, lr],
                        det_bf16_bytes(hc_h * lr, 5, 0.2),
                    ),
                    (
                        "model.layers.0.attn_hyper_connection.hc_norm.weight",
                        "BF16",
                        vec![hc_h],
                        det_bf16_bytes(hc_h, 10, 0.05),
                    ),
                    (
                        "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                        "BF16",
                        vec![lr, hc_h],
                        det_bf16_bytes(lr * hc_h, 11, 0.2),
                    ),
                    (
                        "model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
                        "BF16",
                        vec![hc_h, lr],
                        det_bf16_bytes(hc_h * lr, 12, 0.2),
                    ),
                    (
                        "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                        "BF16",
                        vec![hc, hc_h],
                        det_bf16_bytes(hc * hc_h, 13, 0.2),
                    ),
                    (
                        "model.layers.0.mlp_hyper_connection.hc_norm.weight",
                        "BF16",
                        vec![hc_h],
                        det_bf16_bytes(hc_h, 14, 0.05),
                    ),
                    (
                        "model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
                        "BF16",
                        vec![lr, hc_h],
                        det_bf16_bytes(lr * hc_h, 15, 0.2),
                    ),
                    (
                        "model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
                        "BF16",
                        vec![hc_h, lr],
                        det_bf16_bytes(hc_h * lr, 16, 0.2),
                    ),
                    (
                        "model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
                        "BF16",
                        vec![hc, hc_h],
                        det_bf16_bytes(hc * hc_h, 17, 0.2),
                    ),
                    (
                        "model.layers.0.self_attn.q_proj.weight",
                        "BF16",
                        vec![2 * nh * hd, h],
                        det_bf16_bytes(2 * nh * hd * h, 20, 0.2),
                    ),
                    (
                        "model.layers.0.self_attn.k_proj.weight",
                        "BF16",
                        vec![nkv * hd, h],
                        det_bf16_bytes(nkv * hd * h, 21, 0.2),
                    ),
                    (
                        "model.layers.0.self_attn.v_proj.weight",
                        "BF16",
                        vec![nkv * hd, h],
                        det_bf16_bytes(nkv * hd * h, 22, 0.2),
                    ),
                    (
                        "model.layers.0.self_attn.o_proj.weight",
                        "BF16",
                        vec![h, nh * hd],
                        det_bf16_bytes(h * nh * hd, 23, 0.2),
                    ),
                    (
                        "model.layers.0.self_attn.q_norm.weight",
                        "BF16",
                        vec![hd],
                        det_bf16_bytes(hd, 24, 0.05),
                    ),
                    (
                        "model.layers.0.self_attn.k_norm.weight",
                        "BF16",
                        vec![hd],
                        det_bf16_bytes(hd, 25, 0.05),
                    ),
                    (
                        "model.layers.0.self_attn.indexer.index_qk_proj.weight",
                        "BF16",
                        vec![(2 + 1) * hd, h],
                        det_bf16_bytes(3 * hd * h, 26, 0.2),
                    ),
                    (
                        "model.layers.0.self_attn.indexer.q_layernorm.weight",
                        "BF16",
                        vec![hd],
                        det_bf16_bytes(hd, 27, 0.05),
                    ),
                    (
                        "model.layers.0.self_attn.indexer.k_layernorm.weight",
                        "BF16",
                        vec![hd],
                        det_bf16_bytes(hd, 28, 0.05),
                    ),
                    (
                        "model.layers.0.mlp.gate.weight",
                        "BF16",
                        vec![n_exp, h],
                        det_bf16_bytes(n_exp * h, 30, 0.2),
                    ),
                    (
                        "model.layers.0.mlp.experts.gate_up_proj",
                        "BF16",
                        vec![n_exp, 2 * inter, h],
                        det_bf16_bytes(n_exp * 2 * inter * h, 31, 0.2),
                    ),
                    (
                        "model.layers.0.mlp.experts.down_proj",
                        "BF16",
                        vec![n_exp, h, inter],
                        det_bf16_bytes(n_exp * h * inter, 32, 0.2),
                    ),
                    (
                        "model.layers.0.mlp.shared_expert.gate_proj.weight",
                        "BF16",
                        vec![inter, h],
                        det_bf16_bytes(inter * h, 33, 0.2),
                    ),
                    (
                        "model.layers.0.mlp.shared_expert.up_proj.weight",
                        "BF16",
                        vec![inter, h],
                        det_bf16_bytes(inter * h, 34, 0.2),
                    ),
                    (
                        "model.layers.0.mlp.shared_expert.down_proj.weight",
                        "BF16",
                        vec![h, inter],
                        det_bf16_bytes(h * inter, 35, 0.2),
                    ),
                    (
                        "model.layers.0.mlp.shared_expert_gate.weight",
                        "BF16",
                        vec![1, h],
                        det_bf16_bytes(h, 36, 0.2),
                    ),
                    (
                        "model.layers.0.ple.key_proj.weight",
                        "BF16",
                        vec![hc_h, ple_embed_dim],
                        det_bf16_bytes(hc_h * ple_embed_dim, 40, 0.25),
                    ),
                    (
                        "model.layers.0.ple.value_proj.weight",
                        "BF16",
                        vec![h, ple_embed_dim],
                        det_bf16_bytes(h * ple_embed_dim, 41, 0.25),
                    ),
                    (
                        "model.layers.0.ple.norm_key.weight",
                        "BF16",
                        vec![hc_h],
                        det_bf16_bytes(hc_h, 42, 0.05),
                    ),
                    (
                        "model.layers.0.ple.norm_query.weight",
                        "BF16",
                        vec![hc_h],
                        det_bf16_bytes(hc_h, 43, 0.05),
                    ),
                    (
                        "model.layers.0.ple.norm_conv.weight",
                        "BF16",
                        vec![hc_h],
                        det_bf16_bytes(hc_h, 44, 0.05),
                    ),
                    (
                        "model.layers.0.ple.conv1d.weight",
                        "BF16",
                        vec![hc_h, 1, 4],
                        det_bf16_bytes(hc_h * 4, 45, 0.2),
                    ),
                    (
                        "model.layers.0.ple.ple_embedding.layer_multipliers",
                        "I64",
                        vec![3],
                        i64_to_le_bytes(&custom_mults),
                    ),
                    (
                        "model.layers.0.ple.ple_embedding.ngram_heads_vocab_sizes",
                        "I64",
                        vec![4],
                        i64_to_le_bytes(&custom_sizes),
                    ),
                    (
                        "model.layers.0.ple.ple_embedding.ngram_heads_offsets",
                        "I64",
                        vec![4],
                        i64_to_le_bytes(&custom_offsets),
                    ),
                    (
                        "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
                        "BF16",
                        vec![8, head_dim_ple],
                        det_bf16_bytes(8 * head_dim_ple, 50, ple_scale),
                    ),
                    (
                        "model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight",
                        "BF16",
                        vec![8, head_dim_ple],
                        det_bf16_bytes(8 * head_dim_ple, 51, ple_scale),
                    ),
                ]
            };

        let st_path = dir.join("model.safetensors");
        let raw_tensors = build_tensors(0.5);
        write_safetensors(&st_path, &raw_tensors);

        let mut engine = {
            let loader = SafeTensorsLoader::open(&st_path).expect("open qwen4 safetensors");
            CpuResidentEngine::load(&loader, 32, false).expect("load qwen4 resident engine")
            // loader is intentionally dropped here to verify PleShardStore owns its mmap Arc.
        };

        assert!(engine.hyper_mixer.is_some());
        assert!(engine.ple_shards.as_ref().is_some_and(|s| s.has_layer(0)));
        let ple = engine.layers[0].ple.as_ref().expect("layer 0 PLE loaded");
        assert_eq!(ple.layer_multipliers, custom_mults);
        assert_eq!(ple.head_vocab_sizes, custom_sizes);
        assert_eq!(ple.head_offsets, custom_offsets);

        let tokens = [1u32, 2, 3, 4, 5];
        let prefill_logits = engine.forward_logits(&tokens, 0);

        // Reset via truncate(0) and verify PLE + QSA state cleared, then decode token-by-token.
        engine.layers[0].truncate(0, nkv * hd);
        assert!(
            engine.layers[0]
                .ple
                .as_ref()
                .unwrap()
                .state
                .conv_state
                .iter()
                .all(|&v| v == 0.0)
        );
        assert_eq!(engine.layers[0].qsa_state.as_ref().unwrap().total_tokens, 0);

        let mut decode_logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            decode_logits = engine.forward_logits(&[tok], pos);
        }
        assert_eq!(prefill_logits.len(), decode_logits.len());
        for (i, (&a, &b)) in prefill_logits.iter().zip(&decode_logits).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "SafeTensors -> CpuResidentEngine prefill vs decode mismatch at {i}: {a} vs {b}"
            );
        }

        // Rebuild with zeroed PLE shard values and confirm logits change (PLE is live, not bypassed).
        let raw_zero = build_tensors(0.0);
        write_safetensors(&st_path, &raw_zero);
        let mut engine_zero = {
            let loader = SafeTensorsLoader::open(&st_path).expect("open zero-ple safetensors");
            CpuResidentEngine::load(&loader, 32, false).expect("load zero-ple engine")
        };
        let zero_logits = engine_zero.forward_logits(&tokens, 0);
        let max_diff = prefill_logits
            .iter()
            .zip(zero_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "expected PLE shard values to affect logits, max_diff={max_diff}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
