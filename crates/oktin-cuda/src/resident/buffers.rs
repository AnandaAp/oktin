#[cfg(feature = "cuda")]
use super::ffi::*;
#[cfg(feature = "cuda")]
use crate::CudaError;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

/// RAII GPU VRAM allocation tied to its originating CUDA device. Automatically calls `cudaFree` on drop.
#[cfg(feature = "cuda")]
pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
    device_id: i32,
}

#[cfg(feature = "cuda")]
unsafe impl Send for DeviceBuf {}
#[cfg(feature = "cuda")]
unsafe impl Sync for DeviceBuf {}

#[cfg(feature = "cuda")]
impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self, CudaError> {
        let mut dev: i32 = 0;
        let _ = unsafe { oktin_cuda_get_device(&mut dev) };
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { oktin_cuda_malloc(&mut ptr, bytes.max(4)) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(Self {
            ptr,
            bytes,
            device_id: dev,
        })
    }

    pub fn alloc_on(device_id: i32, bytes: usize) -> Result<Self, CudaError> {
        let mut prev: i32 = 0;
        let _ = unsafe { oktin_cuda_get_device(&mut prev) };
        if prev != device_id {
            let rc = unsafe { oktin_cuda_set_device(device_id) };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { oktin_cuda_malloc(&mut ptr, bytes.max(4)) };
        if prev != device_id {
            let _ = unsafe { oktin_cuda_set_device(prev) };
        }
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(Self {
            ptr,
            bytes,
            device_id,
        })
    }

    pub fn upload_bytes(data: &[u8]) -> Result<Self, CudaError> {
        let buf = Self::alloc(data.len())?;
        let rc =
            unsafe { oktin_cuda_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, data.len()) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(buf)
    }

    pub fn upload_bytes_on(device_id: i32, data: &[u8]) -> Result<Self, CudaError> {
        let mut prev: i32 = 0;
        let _ = unsafe { oktin_cuda_get_device(&mut prev) };
        if prev != device_id {
            let rc = unsafe { oktin_cuda_set_device(device_id) };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
        }
        let res = Self::upload_bytes(data);
        if prev != device_id {
            let _ = unsafe { oktin_cuda_set_device(prev) };
        }
        res
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn as_f32_ptr(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(feature = "cuda")]
impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let mut prev: i32 = 0;
                let _ = oktin_cuda_get_device(&mut prev);
                if prev != self.device_id {
                    let _ = oktin_cuda_set_device(self.device_id);
                }
                let _ = oktin_cuda_free(self.ptr);
                if prev != self.device_id {
                    let _ = oktin_cuda_set_device(prev);
                }
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// IEEE-754 round-to-nearest-even conversion from `f32` to `bfloat16` bits.
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        return if (bits & 0x007F_FFFF) != 0 {
            ((bits >> 16) as u16) | 0x0040
        } else {
            (bits >> 16) as u16
        };
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Scalar 64-weight `Q4_G64` group quantizer returning `(scale_bf16_bits, eff_scale_f32)`.
#[inline]
pub(crate) fn quantize_group64_bf16scale_scalar(
    group_bf16: &[u8],
    out_packed: &mut [u8],
) -> (u16, f32) {
    debug_assert_eq!(group_bf16.len(), 128);
    debug_assert_eq!(out_packed.len(), 32);
    let bf16_to_f32 =
        |lo: u8, hi: u8| -> f32 { f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16) };
    let mut max_abs = 0.0f32;
    for k in 0..64 {
        let b = k * 2;
        let vf = bf16_to_f32(group_bf16[b], group_bf16[b + 1]);
        let v = if vf.is_finite() { vf.abs() } else { 0.0 };
        if v > max_abs {
            max_abs = v;
        }
    }
    let raw_scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
    let scale_bf16 = f32_to_bf16_bits(raw_scale);
    let eff_scale = f32::from_bits((scale_bf16 as u32) << 16).max(1e-30);
    let inv_scale = 1.0 / eff_scale;

    for pair in 0..32 {
        let b0 = pair * 4;
        let b1 = pair * 4 + 2;
        let v0_raw = bf16_to_f32(group_bf16[b0], group_bf16[b0 + 1]);
        let v1_raw = bf16_to_f32(group_bf16[b1], group_bf16[b1 + 1]);
        let v0 = if v0_raw.is_finite() { v0_raw } else { 0.0 };
        let v1 = if v1_raw.is_finite() { v1_raw } else { 0.0 };
        let q0 = (v0 * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
        let q1 = (v1 * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
        out_packed[pair] = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
    }
    (scale_bf16, eff_scale)
}

/// AVX2 64-weight `Q4_G64` group quantizer with BF16-rounded scales and bit-exact
/// round-half-away-from-zero parity against `quantize_group64_bf16scale_scalar`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn quantize_group64_bf16scale_avx2(
    group_bf16: &[u8],
    out_packed: &mut [u8],
) -> (u16, f32) {
    use std::arch::x86_64::*;
    debug_assert_eq!(group_bf16.len(), 128);
    debug_assert_eq!(out_packed.len(), 32);

    let sign_bit = _mm256_set1_ps(-0.0);
    let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);
    let exp_inf = _mm256_set1_epi32(0x7F80_0000);
    let mut vals = [_mm256_setzero_ps(); 8];
    let mut vmax = _mm256_setzero_ps();

    let src_ptr = group_bf16.as_ptr();
    for (i, slot) in vals.iter_mut().enumerate() {
        // SAFETY: group_bf16 has 128 bytes; i * 16 + 16 <= 128.
        let raw = unsafe { _mm_loadu_si128(src_ptr.add(i * 16) as *const __m128i) };
        let bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16);
        let abs_bits = _mm256_and_si256(bits, abs_mask);
        let finite_mask = _mm256_cmpgt_epi32(exp_inf, abs_bits);
        let vf = _mm256_and_ps(_mm256_castsi256_ps(bits), _mm256_castsi256_ps(finite_mask));
        *slot = vf;
        let av = _mm256_andnot_ps(sign_bit, vf);
        vmax = _mm256_max_ps(vmax, av);
    }

    let hi128 = _mm256_extractf128_ps(vmax, 1);
    let lo128 = _mm256_castps256_ps128(vmax);
    let m4 = _mm_max_ps(lo128, hi128);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 0x01));
    let max_abs = _mm_cvtss_f32(m1);

    let raw_scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
    let scale_bf16 = f32_to_bf16_bits(raw_scale);
    let eff_scale = f32::from_bits((scale_bf16 as u32) << 16).max(1e-30);
    let inv_scale_v = _mm256_set1_ps(1.0 / eff_scale);
    let lo_clamp = _mm256_set1_ps(-8.0);
    let hi_clamp = _mm256_set1_ps(7.0);
    let half_down = _mm256_set1_ps(f32::from_bits(0x3EFF_FFFF));
    let bias8 = _mm256_set1_epi32(8);
    let nibble_mul = _mm_set1_epi16(0x1001);

    let dst_ptr = out_packed.as_mut_ptr();
    for chunk in 0..4 {
        let a_scaled = _mm256_mul_ps(vals[chunk * 2], inv_scale_v);
        let a_clamped = _mm256_min_ps(_mm256_max_ps(a_scaled, lo_clamp), hi_clamp);
        let a_round_off = _mm256_or_ps(_mm256_and_ps(a_clamped, sign_bit), half_down);
        let qa = _mm256_add_epi32(_mm256_cvttps_epi32(_mm256_add_ps(a_clamped, a_round_off)), bias8);

        let b_scaled = _mm256_mul_ps(vals[chunk * 2 + 1], inv_scale_v);
        let b_clamped = _mm256_min_ps(_mm256_max_ps(b_scaled, lo_clamp), hi_clamp);
        let b_round_off = _mm256_or_ps(_mm256_and_ps(b_clamped, sign_bit), half_down);
        let qb = _mm256_add_epi32(_mm256_cvttps_epi32(_mm256_add_ps(b_clamped, b_round_off)), bias8);

        let p16 = _mm256_packus_epi32(qa, qb);
        let p16_ord = _mm256_permute4x64_epi64(p16, 0xD8);
        let u8_16 = _mm_packus_epi16(
            _mm256_castsi256_si128(p16_ord),
            _mm256_extracti128_si256(p16_ord, 1),
        );
        let nib16 = _mm_maddubs_epi16(u8_16, nibble_mul);
        let packed8 = _mm_packus_epi16(nib16, nib16);
        // SAFETY: out_packed has 32 bytes; chunk * 8 + 8 <= 32.
        unsafe { _mm_storel_epi64(dst_ptr.add(chunk * 8) as *mut __m128i, packed8) };
    }

    (scale_bf16, eff_scale)
}

/// Symmetric group-wise Q4 (group_size = 64) quantizer for BF16 weight bytes `[out_dim, in_dim]`.
/// Returns `(packed_u8, scales_f32)` with scales pre-rounded to BF16 (round-to-nearest-even) so
/// quantized nibbles match the exact effective scale stored on GPU.
#[cfg(feature = "cuda")]
pub fn quantize_bf16_to_q4_g64(
    raw_bf16: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<f32>) {
    let groups_per_row = in_dim / 64;
    let packed_per_row = in_dim / 2;
    let mut packed = vec![0u8; out_dim * packed_per_row];
    let mut scales = vec![0.0f32; out_dim * groups_per_row];

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");

    // Parallelize row quantization across physical CPU cores to slash cold-start latency
    // on larger models (3B/7B+).
    use rayon::prelude::*;
    packed
        .par_chunks_mut(packed_per_row)
        .zip(scales.par_chunks_mut(groups_per_row))
        .enumerate()
        .for_each(|(row, (row_packed, row_scales))| {
            let row_bytes = &raw_bf16[row * in_dim * 2..(row + 1) * in_dim * 2];
            for g in 0..groups_per_row {
                let group_in = &row_bytes[g * 128..(g + 1) * 128];
                let group_out = &mut row_packed[g * 32..(g + 1) * 32];
                #[cfg(target_arch = "x86_64")]
                let (_, eff_scale) = if use_avx2 {
                    // SAFETY: AVX2 is runtime-verified above; slice lengths are 128 and 32.
                    unsafe { quantize_group64_bf16scale_avx2(group_in, group_out) }
                } else {
                    quantize_group64_bf16scale_scalar(group_in, group_out)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let (_, eff_scale) = quantize_group64_bf16scale_scalar(group_in, group_out);
                row_scales[g] = eff_scale;
            }
        });
    (packed, scales)
}

/// Reusable host staging buffers for streaming SafeTensors -> Q4_G64 -> VRAM uploads.
/// Eliminates 3–4 transient heap allocations per tensor on cold start.
#[cfg(feature = "cuda")]
#[derive(Default)]
pub struct Q4UploadStaging {
    pub packed: Vec<u8>,
    pub scales_bf16: Vec<u8>,
    pub bf16_scratch: Vec<u8>,
}

/// Quantizes BF16 `[out_dim, in_dim]` bytes directly into reusable `(packed, scales_bf16)` buffers,
/// skipping the intermediate `Vec<f32>` scales allocation.
#[cfg(feature = "cuda")]
pub fn quantize_bf16_to_q4_g64_into(
    raw_bf16: &[u8],
    out_dim: usize,
    in_dim: usize,
    staging: &mut Q4UploadStaging,
) -> bool {
    if !in_dim.is_multiple_of(64) || raw_bf16.len() != out_dim * in_dim * 2 {
        return false;
    }
    let groups_per_row = in_dim / 64;
    let packed_per_row = in_dim / 2;
    let scales_bytes_per_row = groups_per_row * 2;
    staging.packed.resize(out_dim * packed_per_row, 0);
    staging
        .scales_bf16
        .resize(out_dim * scales_bytes_per_row, 0);

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");

    use rayon::prelude::*;
    staging
        .packed
        .par_chunks_mut(packed_per_row)
        .zip(staging.scales_bf16.par_chunks_mut(scales_bytes_per_row))
        .enumerate()
        .for_each(|(row, (row_packed, row_scales))| {
            let row_bytes = &raw_bf16[row * in_dim * 2..(row + 1) * in_dim * 2];
            for g in 0..groups_per_row {
                let group_in = &row_bytes[g * 128..(g + 1) * 128];
                let group_out = &mut row_packed[g * 32..(g + 1) * 32];
                #[cfg(target_arch = "x86_64")]
                let (scale_bf16, _) = if use_avx2 {
                    // SAFETY: AVX2 is runtime-verified above; slice lengths are 128 and 32.
                    unsafe { quantize_group64_bf16scale_avx2(group_in, group_out) }
                } else {
                    quantize_group64_bf16scale_scalar(group_in, group_out)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let (scale_bf16, _) = quantize_group64_bf16scale_scalar(group_in, group_out);
                row_scales[g * 2..g * 2 + 2].copy_from_slice(&scale_bf16.to_le_bytes());
            }
        });
    true
}

#[cfg(feature = "cuda")]
pub enum DeviceWeight {
    Bf16(DeviceBuf),
    Q4 { data: DeviceBuf, scales: DeviceBuf },
}

/// Arguments for [`DeviceWeight::gemm_batch_dp4a`].
#[cfg(feature = "cuda")]
pub struct GemmBatchDp4aArgs {
    pub d_x: *const f32,
    pub d_x_pairs: *const c_void,
    pub d_x_scales: *const f32,
    pub d_x_bias: *const f32,
    pub d_out: *mut f32,
    pub batch_m: i32,
    pub out_dim: i32,
    pub in_dim: i32,
}

#[cfg(feature = "cuda")]
impl DeviceWeight {
    pub fn upload_bf16(raw: &[u8]) -> Result<Self, CudaError> {
        Ok(Self::Bf16(DeviceBuf::upload_bytes(raw)?))
    }

    pub fn upload_q4_raw(packed: &[u8], scales_bf16: &[u8]) -> Result<Self, CudaError> {
        Ok(Self::Q4 {
            data: DeviceBuf::upload_bytes(packed)?,
            scales: DeviceBuf::upload_bytes(scales_bf16)?,
        })
    }

    pub fn quantize_bf16_to_q4_g64_packed(
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Option<(Vec<u8>, Vec<u8>)> {
        if !in_dim.is_multiple_of(64) || raw.len() != out_dim * in_dim * 2 {
            return None;
        }
        let (packed, scales) = quantize_bf16_to_q4_g64(raw, out_dim, in_dim);
        let mut scales_bf16 = Vec::with_capacity(scales.len() * 2);
        for s in scales {
            let bits = f32_to_bf16_bits(s);
            scales_bf16.extend_from_slice(&bits.to_le_bytes());
        }
        Some((packed, scales_bf16))
    }

    pub fn upload_q4_from_bf16(
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, CudaError> {
        if let Some((packed, scales_bf16)) =
            Self::quantize_bf16_to_q4_g64_packed(raw, out_dim, in_dim)
        {
            Self::upload_q4_raw(&packed, &scales_bf16)
        } else {
            Self::upload_bf16(raw)
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Bf16(b) => b.bytes(),
            Self::Q4 { data, scales } => data.bytes() + scales.bytes(),
        }
    }

    /// Launches the BF16 or Q4_G64 GEMV kernel into `d_out`.
    ///
    /// # Safety
    /// `d_x` must be 16-byte aligned (for `float4` vector loads) and point to at least `in_dim`
    /// valid device `f32` elements; `d_out` must point to at least `out_dim` writable device
    /// `f32` elements. For `Q4` weights, `in_dim` must be a multiple of 64.
    #[inline]
    pub unsafe fn gemv(&self, d_x: *const f32, d_out: *mut f32, out_dim: i32, in_dim: i32) -> i32 {
        unsafe {
            match self {
                Self::Bf16(b) => oktin_bf16_gemv_fast(b.as_ptr(), d_x, d_out, out_dim, in_dim),
                Self::Q4 { data, scales } => oktin_q4_gemv_fast(
                    data.as_ptr() as *const u8,
                    scales.as_ptr() as *const c_void,
                    d_x,
                    d_out,
                    out_dim,
                    in_dim,
                ),
            }
        }
    }

    /// Launches the batched BF16 or Q4_G64 prefill GEMM kernel into `d_out`.
    /// # Safety
    /// For `Q4` weights with `in_dim % 64 == 0`, `d_x_pairs`, `d_x_scales`, and `d_x_bias` must
    /// hold the `oktin_quantize_q8_g64_batch` output for `d_x`.
    #[inline]
    pub unsafe fn gemm_batch_dp4a(&self, args: GemmBatchDp4aArgs) -> i32 {
        let GemmBatchDp4aArgs {
            d_x,
            d_x_pairs,
            d_x_scales,
            d_x_bias,
            d_out,
            batch_m,
            out_dim,
            in_dim,
        } = args;
        unsafe {
            match self {
                Self::Bf16(b) => {
                    if batch_m > 64 && out_dim > 0 && in_dim > 0 {
                        // SAFETY: Caller guarantees `d_x` holds at least `batch_m * in_dim` valid f32
                        // elements, `d_out` holds at least `batch_m * out_dim` writable f32 elements,
                        // and `b` holds the BF16 weight matrix `[out_dim, in_dim]`.
                        // Benchmarked 1.45x-1.73x faster than `oktin_bf16_gemv_matmul` on RTX 3050 for M > 64.
                        crate::mini_blas::bf16_gemm_device(
                            b.as_ptr(),
                            d_x,
                            d_out,
                            batch_m as usize,
                            out_dim as usize,
                            in_dim as usize,
                        )
                    } else {
                        oktin_bf16_gemv_matmul(b.as_ptr(), d_x, d_out, batch_m, out_dim, in_dim)
                    }
                }
                Self::Q4 { data, scales } => {
                    if in_dim > 0 && (in_dim % 64) == 0 {
                        oktin_q4_gemm_dp4a_prefill(
                            data.as_ptr() as *const u8,
                            scales.as_ptr() as *const c_void,
                            d_x_pairs,
                            d_x_scales,
                            d_x_bias,
                            d_out,
                            batch_m,
                            out_dim,
                            in_dim,
                        )
                    } else {
                        oktin_q4_gemm_prefill(
                            data.as_ptr() as *const u8,
                            scales.as_ptr() as *const c_void,
                            d_x,
                            d_out,
                            batch_m,
                            out_dim,
                            in_dim,
                        )
                    }
                }
            }
        }
    }

    /// Stream-explicit variant of [`Self::gemm_batch_dp4a`] that dispatches the SMEM-tiled
    /// INT8 `__dp4a` prefill kernel on `stream` for `Q4` weights when `batch_m >= 32` and
    /// `in_dim % 64 == 0` (benchmarked 1.86x–4.80x faster on RTX 3050).
    ///
    /// # Safety
    /// Same safety requirements as [`Self::gemm_batch_dp4a`]. Additionally, `stream` must be
    /// the active CUDA stream for preceding/subsequent kernels so launches stay ordered.
    #[inline]
    pub unsafe fn gemm_batch_dp4a_on_stream(
        &self,
        args: GemmBatchDp4aArgs,
        stream: *mut c_void,
    ) -> i32 {
        if args.batch_m > 64
            && args.out_dim > 0
            && args.in_dim > 0
            && let Self::Bf16(b) = self
        {
            // SAFETY: Caller satisfies all `gemm_batch_dp4a` preconditions and `stream` matches
            // surrounding launches on `self.decode_stream` (avoids implicit stream-0 sync).
            return unsafe {
                crate::mini_blas::bf16_gemm_device_on_stream(
                    b.as_ptr(),
                    args.d_x,
                    args.d_out,
                    args.batch_m as usize,
                    args.out_dim as usize,
                    args.in_dim as usize,
                    stream,
                )
            };
        }
        if args.batch_m >= 32
            && args.out_dim > 0
            && args.in_dim > 0
            && (args.in_dim % 64) == 0
            && let Self::Q4 { data, scales } = self
        {
            // SAFETY: Caller guarantees `args` pointers match `[out_dim, in_dim/2]`,
            // `[out_dim, in_dim/64]`, `[batch_m, in_dim/8]`, `[batch_m, in_dim/64]`, and
            // `[batch_m, out_dim]` with `in_dim % 64 == 0`, and `stream` is the active stream.
            return unsafe {
                crate::mini_blas::q4_dp4a_prefill_device(crate::mini_blas::Q4Dp4aPrefillArgs {
                    d_weight_q4: data.as_ptr() as *const u8,
                    d_scales_bf16: scales.as_ptr() as *const c_void,
                    d_x_pairs: args.d_x_pairs,
                    d_x_scales: args.d_x_scales,
                    d_x_bias: args.d_x_bias,
                    d_out: args.d_out,
                    m: args.batch_m as usize,
                    n: args.out_dim as usize,
                    k: args.in_dim as usize,
                    stream,
                })
            };
        }
        // SAFETY: Caller satisfies all `gemm_batch_dp4a` preconditions.
        unsafe { self.gemm_batch_dp4a(args) }
    }

    #[inline]
    pub fn q4_ptrs(&self) -> Option<(*const u8, *const c_void)> {
        match self {
            Self::Q4 { data, scales } => {
                Some((data.as_ptr() as *const u8, scales.as_ptr() as *const c_void))
            }
            Self::Bf16(_) => None,
        }
    }
}

#[cfg(feature = "cuda")]
pub struct ResidentLayerWeights {
    pub in_norm: DeviceBuf,
    pub q_w: DeviceWeight,
    pub q_b: Option<DeviceBuf>,
    pub q_norm: Option<DeviceBuf>,
    pub k_w: DeviceWeight,
    pub k_b: Option<DeviceBuf>,
    pub k_norm: Option<DeviceBuf>,
    pub v_w: DeviceWeight,
    pub v_b: Option<DeviceBuf>,
    pub o_w: DeviceWeight,
    pub post_norm: DeviceBuf,
    pub gate_w: DeviceWeight,
    pub up_w: DeviceWeight,
    pub down_w: DeviceWeight,
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct ResidentConfig {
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
}

/// Sampling configuration and logit sampler re-exported from `oktin_backend::math`
/// (zero dependency on `oktin-core`).
#[cfg(feature = "cuda")]
pub use oktin_backend::math::{SamplingConfig, sample_logits};

#[cfg(feature = "cuda")]
pub(super) struct PrefillScratch {
    pub(super) max_m: usize,
    pub(super) b_tokens: DeviceBuf,
    pub(super) b_hidden: DeviceBuf,
    pub(super) b_normed: DeviceBuf,
    pub(super) b_q: DeviceBuf,
    pub(super) b_k: DeviceBuf,
    pub(super) b_v: DeviceBuf,
    pub(super) b_attn: DeviceBuf,
    pub(super) b_proj: DeviceBuf,
    pub(super) b_gate: DeviceBuf,
    pub(super) b_up: DeviceBuf,
    pub(super) b_x_pairs: DeviceBuf,
    pub(super) b_x_scales: DeviceBuf,
    pub(super) b_x_bias: DeviceBuf,
}

#[cfg(feature = "cuda")]
impl PrefillScratch {
    pub(super) fn alloc(cfg: &ResidentConfig, max_m: usize) -> Result<Self, CudaError> {
        let max_dim = cfg.hidden.max(cfg.q_dim).max(cfg.inter_dim);
        let max_pairs = max_m * max_dim.div_ceil(8);
        let max_groups = max_m * max_dim.div_ceil(64);
        Ok(Self {
            max_m,
            b_tokens: DeviceBuf::alloc(max_m * 4)?,
            b_hidden: DeviceBuf::alloc(max_m * cfg.hidden * 4)?,
            b_normed: DeviceBuf::alloc(max_m * cfg.hidden * 4)?,
            b_q: DeviceBuf::alloc(max_m * cfg.q_dim * 4)?,
            b_k: DeviceBuf::alloc(max_m * cfg.kv_dim * 4)?,
            b_v: DeviceBuf::alloc(max_m * cfg.kv_dim * 4)?,
            b_attn: DeviceBuf::alloc(max_m * cfg.q_dim * 4)?,
            b_proj: DeviceBuf::alloc(max_m * cfg.hidden * 4)?,
            b_gate: DeviceBuf::alloc(max_m * cfg.inter_dim * 4)?,
            b_up: DeviceBuf::alloc(max_m * cfg.inter_dim * 4)?,
            b_x_pairs: DeviceBuf::alloc(max_pairs * 8)?,
            b_x_scales: DeviceBuf::alloc(max_groups * 4)?,
            b_x_bias: DeviceBuf::alloc(max_groups * 4)?,
        })
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod pr2_simd_tests {
    use super::*;

    #[test]
    fn test_quantize_group64_bf16scale_avx2_bit_exact_parity() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        for case in 0..128 {
            let mut raw = [0u8; 128];
            if case == 0 {
                // all zeros
            } else if case == 1 {
                // non-finite mix
                let vals: [u16; 6] = [0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x8000, 0x3F80];
                for (i, &b) in vals.iter().enumerate() {
                    raw[i * 2..i * 2 + 2].copy_from_slice(&b.to_le_bytes());
                }
            } else {
                for i in 0..64 {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let bits = (seed >> 48) as u16;
                    raw[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
            let mut out_s = [0u8; 32];
            let mut out_a = [0u8; 32];
            let (bf_s, ef_s) = quantize_group64_bf16scale_scalar(&raw, &mut out_s);
            let (bf_a, ef_a) = unsafe { quantize_group64_bf16scale_avx2(&raw, &mut out_a) };
            assert_eq!(bf_s, bf_a, "bf16 scale mismatch on case {case}");
            assert_eq!(ef_s.to_bits(), ef_a.to_bits(), "eff scale mismatch on case {case}");
            assert_eq!(out_s, out_a, "packed nibble mismatch on case {case}");
        }
    }
}
