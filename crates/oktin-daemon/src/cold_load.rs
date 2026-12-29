//! Dynamic streaming cold-load admission, cache-backend tagging, and safe page eviction.
//!
//! Covers PR-C invariants:
//! - Strict `OKTIN_QUANT_DEVICE=auto|cpu|gpu` parsing (unknown values hard-error).
//! - Exact VRAM admission formula with explicit staging headroom (`64 MiB`) and CUDA overhead (`512 MiB`).
//! - `gpu` policy fails fast with diagnostics on `sm < 60`, missing CUDA, or insufficient VRAM.
//! - Cache backend tags (`"cpu_v1"` / `"cuda_v1"`) prevent silent cross-backend cache reuse.
//! - Inward page-aligned `posix_fadvise(..., POSIX_FADV_DONTNEED)` on Linux only (safe no-op on macOS/Windows).

use std::fs::File;

pub const CUDA_CONTEXT_OVERHEAD_BYTES: u64 = 512 * 1024 * 1024;
pub const STAGING_HEADROOM_BYTES: u64 = 64 * 1024 * 1024;
pub const MIN_GPU_QUANT_SM: u32 = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantDevicePolicy {
    Auto,
    Cpu,
    Gpu,
}

impl QuantDevicePolicy {
    /// Parses `OKTIN_QUANT_DEVICE` strictly (`auto` default when unset/empty).
    pub fn parse_str(raw: Option<&str>) -> Result<Self, String> {
        let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Auto);
        };
        if val.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else if val.eq_ignore_ascii_case("cpu") {
            Ok(Self::Cpu)
        } else if val.eq_ignore_ascii_case("gpu") {
            Ok(Self::Gpu)
        } else {
            Err(format!(
                "invalid OKTIN_QUANT_DEVICE value '{val}' (expected: auto | cpu | gpu)"
            ))
        }
    }

    pub fn from_env() -> Result<Self, String> {
        match std::env::var("OKTIN_QUANT_DEVICE") {
            Ok(val) => Self::parse_str(Some(&val)),
            Err(std::env::VarError::NotPresent) => Ok(Self::Auto),
            Err(e) => Err(format!("failed to read OKTIN_QUANT_DEVICE: {e}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantBackend {
    Cpu,
    Gpu,
}

impl QuantBackend {
    pub fn cache_tag(self) -> &'static str {
        match self {
            Self::Cpu => "cpu_v1",
            Self::Gpu => "cuda_v1",
        }
    }
}

/// Returns `true` iff a cached `.oktin` file tagged with `stored_tag` is safe to reuse
/// under `active_backend`. Mismatched or missing tags require a clean rebuild.
pub fn cache_metadata_compatible(stored_tag: Option<&str>, active_backend: QuantBackend) -> bool {
    matches!(stored_tag, Some(tag) if tag == active_backend.cache_tag())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantAdmissionInput {
    pub cuda_available: bool,
    /// Combined SM version (e.g. 50 for sm_50, 75 for sm_75, 80 for sm_80).
    pub sm_version: u32,
    pub free_vram_bytes: u64,
    pub model_q4_bytes: u64,
    pub kv_cache_bytes: u64,
    pub prefill_scratch_bytes: u64,
    pub max_tensor_bf16_bytes: u64,
    pub max_tensor_q4_bytes: u64,
    pub max_scales_bytes: u64,
}

impl QuantAdmissionInput {
    pub fn max_layer_staging_bytes(self) -> u64 {
        self.max_tensor_bf16_bytes
            .saturating_add(self.max_tensor_q4_bytes)
            .saturating_add(self.max_scales_bytes)
            .saturating_add(STAGING_HEADROOM_BYTES)
    }

    pub fn required_vram_bytes(self) -> u64 {
        self.model_q4_bytes
            .saturating_add(self.kv_cache_bytes)
            .saturating_add(self.prefill_scratch_bytes)
            .saturating_add(CUDA_CONTEXT_OVERHEAD_BYTES)
            .saturating_add(self.max_layer_staging_bytes())
    }
}

/// Selects the quantization backend under the strict PR-C admission contract.
pub fn admit_gpu_quantization(
    input: QuantAdmissionInput,
    policy: QuantDevicePolicy,
) -> Result<QuantBackend, String> {
    if policy == QuantDevicePolicy::Cpu {
        return Ok(QuantBackend::Cpu);
    }

    let required = input.required_vram_bytes();
    let ineligible_reason = if !input.cuda_available {
        Some("CUDA device is not available".to_string())
    } else if input.sm_version < MIN_GPU_QUANT_SM {
        Some(format!(
            "GPU compute capability sm_{} is below minimum sm_{MIN_GPU_QUANT_SM} required for GPU quantization",
            input.sm_version
        ))
    } else if input.free_vram_bytes < required {
        Some(format!(
            "insufficient free VRAM for GPU quantization (free={} MiB, required={} MiB)",
            input.free_vram_bytes / (1024 * 1024),
            required / (1024 * 1024),
        ))
    } else {
        None
    };

    match (policy, ineligible_reason) {
        (_, None) => Ok(QuantBackend::Gpu),
        (QuantDevicePolicy::Auto, Some(_)) => Ok(QuantBackend::Cpu),
        (QuantDevicePolicy::Gpu, Some(reason)) => {
            Err(format!("OKTIN_QUANT_DEVICE=gpu rejected: {reason}"))
        }
        (QuantDevicePolicy::Cpu, _) => unreachable!(),
    }
}

/// Returns `true` when streaming cold-load page eviction should activate
/// (`model_bf16_bytes > 0.6 * ram_avail_bytes`).
pub fn should_stream_evict(model_bf16_bytes: u64, ram_avail_bytes: u64) -> bool {
    if ram_avail_bytes == 0 {
        return false;
    }
    (model_bf16_bytes as u128).saturating_mul(5) > (ram_avail_bytes as u128).saturating_mul(3)
}

/// Computes an **inward** page-aligned byte range `[aligned_start, aligned_end)` so
/// neighboring layers sharing boundary pages are never evicted.
pub fn inward_page_range(start: u64, len: u64, page_size: u64) -> Option<(u64, u64)> {
    if len == 0 || page_size == 0 {
        return None;
    }
    let end = start.checked_add(len)?;
    let aligned_start = start.div_ceil(page_size).checked_mul(page_size)?;
    let aligned_end = (end / page_size).checked_mul(page_size)?;
    if aligned_end > aligned_start {
        Some((aligned_start, aligned_end - aligned_start))
    } else {
        None
    }
}

/// Safely drops already-consumed file-backed pages from the OS page cache.
/// Caller MUST ensure both quantization/H2D and any async cache-writer reads
/// covering `[start, start + len)` have completed before calling.
///
/// - Linux: `posix_fadvise(fd, aligned_start, aligned_len, POSIX_FADV_DONTNEED)`.
/// - macOS / Windows: explicit safe no-op returning `Ok(false)`.
pub fn advise_file_dontneed_inward(
    file: &File,
    start: u64,
    len: u64,
    page_size: u64,
) -> std::io::Result<bool> {
    let Some((off, adv_len)) = inward_page_range(start, len, page_size) else {
        return Ok(false);
    };
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        const POSIX_FADV_DONTNEED: i32 = 4;
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        let off_i64 = i64::try_from(off).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "offset exceeds i64::MAX")
        })?;
        let len_i64 = i64::try_from(adv_len).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "len exceeds i64::MAX")
        })?;
        let rc = unsafe { posix_fadvise(file.as_raw_fd(), off_i64, len_i64, POSIX_FADV_DONTNEED) };
        if rc != 0 {
            return Err(std::io::Error::from_raw_os_error(rc));
        }
        Ok(true)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, off, adv_len);
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_input() -> QuantAdmissionInput {
        QuantAdmissionInput {
            cuda_available: true,
            sm_version: 80,
            free_vram_bytes: 32 * 1024 * 1024 * 1024,
            model_q4_bytes: 16 * 1024 * 1024 * 1024,
            kv_cache_bytes: 4 * 1024 * 1024 * 1024,
            prefill_scratch_bytes: 256 * 1024 * 1024,
            max_tensor_bf16_bytes: 512 * 1024 * 1024,
            max_tensor_q4_bytes: 128 * 1024 * 1024,
            max_scales_bytes: 8 * 1024 * 1024,
        }
    }

    #[test]
    fn test_quant_device_policy_parsing() {
        assert_eq!(
            QuantDevicePolicy::parse_str(None).unwrap(),
            QuantDevicePolicy::Auto
        );
        assert_eq!(
            QuantDevicePolicy::parse_str(Some("")).unwrap(),
            QuantDevicePolicy::Auto
        );
        assert_eq!(
            QuantDevicePolicy::parse_str(Some("AUTO")).unwrap(),
            QuantDevicePolicy::Auto
        );
        assert_eq!(
            QuantDevicePolicy::parse_str(Some("cpu")).unwrap(),
            QuantDevicePolicy::Cpu
        );
        assert_eq!(
            QuantDevicePolicy::parse_str(Some("Gpu")).unwrap(),
            QuantDevicePolicy::Gpu
        );
        assert!(QuantDevicePolicy::parse_str(Some("foo")).is_err());
    }

    #[test]
    fn test_vram_admission_and_fail_fast() {
        let ok_in = base_input();
        assert_eq!(
            admit_gpu_quantization(ok_in, QuantDevicePolicy::Auto).unwrap(),
            QuantBackend::Gpu
        );
        assert_eq!(
            admit_gpu_quantization(ok_in, QuantDevicePolicy::Gpu).unwrap(),
            QuantBackend::Gpu
        );
        assert_eq!(
            admit_gpu_quantization(ok_in, QuantDevicePolicy::Cpu).unwrap(),
            QuantBackend::Cpu
        );

        // sm_50 rejected: Auto falls back to CPU, Gpu fails fast
        let sm50 = QuantAdmissionInput {
            sm_version: 50,
            ..ok_in
        };
        assert_eq!(
            admit_gpu_quantization(sm50, QuantDevicePolicy::Auto).unwrap(),
            QuantBackend::Cpu
        );
        assert!(admit_gpu_quantization(sm50, QuantDevicePolicy::Gpu).is_err());

        // Low VRAM rejected: Auto falls back, Gpu fails fast
        let low_vram = QuantAdmissionInput {
            free_vram_bytes: ok_in.required_vram_bytes() - 1,
            ..ok_in
        };
        assert_eq!(
            admit_gpu_quantization(low_vram, QuantDevicePolicy::Auto).unwrap(),
            QuantBackend::Cpu
        );
        assert!(admit_gpu_quantization(low_vram, QuantDevicePolicy::Gpu).is_err());

        // Missing CUDA rejected
        let no_cuda = QuantAdmissionInput {
            cuda_available: false,
            ..ok_in
        };
        assert_eq!(
            admit_gpu_quantization(no_cuda, QuantDevicePolicy::Auto).unwrap(),
            QuantBackend::Cpu
        );
        assert!(admit_gpu_quantization(no_cuda, QuantDevicePolicy::Gpu).is_err());
    }

    #[test]
    fn test_cache_metadata_compatibility() {
        assert!(cache_metadata_compatible(Some("cpu_v1"), QuantBackend::Cpu));
        assert!(cache_metadata_compatible(
            Some("cuda_v1"),
            QuantBackend::Gpu
        ));
        assert!(!cache_metadata_compatible(
            Some("cpu_v1"),
            QuantBackend::Gpu
        ));
        assert!(!cache_metadata_compatible(
            Some("cuda_v1"),
            QuantBackend::Cpu
        ));
        assert!(!cache_metadata_compatible(None, QuantBackend::Cpu));
        assert!(!cache_metadata_compatible(
            Some("unknown"),
            QuantBackend::Gpu
        ));
    }

    #[test]
    fn test_inward_page_range_and_threshold() {
        let ps = 4096u64;
        // Shares both boundary pages -> nothing evicted
        assert_eq!(inward_page_range(100, 3000, ps), None);
        assert_eq!(inward_page_range(100, 7000, ps), None); // ceil=4096, floor=4096 -> empty
        // Spans full interior page [4096, 8192)
        assert_eq!(inward_page_range(100, 9000, ps), Some((4096, 4096)));
        // Exact aligned range
        assert_eq!(inward_page_range(4096, 8192, ps), Some((4096, 8192)));
        assert_eq!(inward_page_range(0, 0, ps), None);

        // Dynamic >60% RAM threshold
        assert!(!should_stream_evict(60, 100));
        assert!(should_stream_evict(61, 100));
        assert!(!should_stream_evict(50, 0));
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn test_advise_file_dontneed_noop_non_linux() {
        let tmp = std::env::temp_dir().join("oktin_cold_load_noop_test.bin");
        std::fs::write(&tmp, vec![0u8; 16384]).unwrap();
        let file = File::open(&tmp).unwrap();
        assert!(!advise_file_dontneed_inward(&file, 0, 16384, 4096).unwrap());
        drop(file);
        let _ = std::fs::remove_file(&tmp);
    }
}
