//! Dynamic cold-load quantization admission (`OKTIN_QUANT_DEVICE`).
//!
//! - Strict `OKTIN_QUANT_DEVICE=auto|cpu|gpu` parsing (unknown values hard-error).
//! - Explicit VRAM admission formula with staging headroom (`64 MiB`) and CUDA overhead (`512 MiB`).
//! - `gpu` policy fails fast with diagnostics on `sm < 60`, missing CUDA, or insufficient VRAM.
//! - `auto` policy falls back cleanly to CPU quantization when VRAM or SM constraints are not met.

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

/// Selects the quantization backend under the VRAM + SM admission contract.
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
}
