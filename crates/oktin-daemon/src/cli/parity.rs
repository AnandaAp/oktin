use std::process;

/// Runs live runtime-dispatched CPU SIMD kernels against independent scalar `f32` loops.
/// Returns `(name, max_abs_err, passed)` for each kernel check.
pub(crate) fn run_live_cpu_simd_parity() -> Vec<(&'static str, f32, bool)> {
    const N: usize = 128;
    let a: Vec<f32> = (0..N).map(|i| ((i as f32) * 0.13).sin()).collect();
    let b: Vec<f32> = (0..N).map(|i| ((i as f32) * 0.19).cos()).collect();
    let w: Vec<f32> = (0..N)
        .map(|i| 0.5 + ((i as f32) * 0.07).sin() * 0.25)
        .collect();

    // 1. Q4_G64 dot product (dispatches to ARM64 dotprod/NEON or scalar fallback).
    let a_bf16: Vec<u8> = a
        .iter()
        .flat_map(|&v| oktin_quant::quant::f32_to_bf16_bits(v).to_le_bytes())
        .collect();
    let mut packed = vec![0u8; 64];
    let mut scales = vec![0.0f32; 2];
    for g in 0..2 {
        let (_, eff_scale) = oktin_quant::quant::quantize_group64_bf16scale(
            &a_bf16[g * 128..(g + 1) * 128],
            &mut packed[g * 32..(g + 1) * 32],
            true,
        );
        scales[g] = eff_scale;
    }
    let got_q4 = oktin_quant::quant::dot_q4_g64_row(&packed, &scales, &b);
    let mut ref_q4 = 0.0f32;
    for (g, &scale) in scales.iter().enumerate() {
        let mut gsum = 0.0f32;
        for pair in 0..32 {
            let byte = packed[g * 32 + pair];
            let q0 = ((byte & 0x0F) as i32 - 8) as f32;
            let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
            gsum += q0 * b[g * 64 + pair * 2] + q1 * b[g * 64 + pair * 2 + 1];
        }
        ref_q4 += gsum * scale;
    }
    let q4_err = (got_q4 - ref_q4).abs();
    // On ARM64 dotprod, `dot_q4_g64_row` quantizes activations `x` to per-group INT8 (`[-127, 127]`),
    // introducing ~0.01 quantization drift vs pure FP32 scalar accumulation.
    let q4_tol = (ref_q4.abs() * 0.02).max(0.02);
    let q4_ok = got_q4.is_finite() && q4_err.is_finite() && q4_err <= q4_tol;

    // 2. dot_product (runtime AVX2/AVX-512/NEON vs scalar).
    let got_dot = oktin_core::dot_product(&a, &b);
    let ref_dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
    let dot_err = (got_dot - ref_dot).abs();
    let dot_ok = dot_err.is_finite() && dot_err <= 1e-4;

    // 3. rms_norm_weighted (runtime SIMD vs scalar).
    let eps = 1e-5f32;
    let got_rms = oktin_core::rms_norm_weighted(&a, &w, eps);
    let mean_sq = a.iter().map(|v| v * v).sum::<f32>() / (N as f32);
    let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();
    let rms_err = got_rms
        .iter()
        .zip(a.iter().zip(w.iter()))
        .map(|(&got, (&av, &wv))| (got - av * inv_rms * wv).abs())
        .fold(0.0f32, f32::max);
    let rms_ok = rms_err.is_finite() && rms_err <= 1e-4;

    // 4. swiglu (runtime SIMD vs scalar).
    let got_swiglu = oktin_core::swiglu(&a, &b);
    let swiglu_err = got_swiglu
        .iter()
        .zip(a.iter().zip(b.iter()))
        .map(|(&got, (&g, &u))| (got - (g / (1.0 + (-g).exp())) * u).abs())
        .fold(0.0f32, f32::max);
    let swiglu_ok = swiglu_err.is_finite() && swiglu_err <= 1e-4;

    vec![
        ("cpu_simd_q4_g64_dot", q4_err, q4_ok),
        ("cpu_simd_dot_f32", dot_err, dot_ok),
        ("cpu_simd_rmsnorm", rms_err, rms_ok),
        ("cpu_simd_swiglu", swiglu_err, swiglu_ok),
    ]
}

pub fn cmd_parity(args: &[String]) {
    let all_backends = args.iter().any(|a| a == "--all-backends");
    let reports = oktin_backend::parity::run_reference_18op_oracle();
    let passed = reports.iter().filter(|r| r.passed).count();
    let mut failed = reports.len().saturating_sub(passed);
    println!("=== Oktin 18-Op Canonical Parity Oracle ===");
    for r in &reports {
        let status = if r.passed { "PASS" } else { "FAIL" };
        println!(
            "[{status}] {:<22} max_abs={:.2e} cos_sim={:.6} nan={} inf={}",
            r.op.as_str(),
            r.max_abs_err,
            r.cosine_sim,
            r.nan_count,
            r.inf_count
        );
    }
    let cpu_simd = run_live_cpu_simd_parity();
    let cpu_simd_passed = cpu_simd.iter().filter(|r| r.2).count();
    let cpu_simd_failed = cpu_simd.len().saturating_sub(cpu_simd_passed);
    failed += cpu_simd_failed;
    for (name, err, ok) in &cpu_simd {
        let tag = if *ok {
            "CPU-SIMD-PASS"
        } else {
            "CPU-SIMD-FAIL"
        };
        println!("[{tag}] {name:<22} max_abs={err:.2e}");
    }
    if all_backends {
        let mut cuda_failed = false;
        let cuda_status = if cfg!(feature = "cuda") {
            match oktin_cuda::run_live_cuda_parity() {
                Ok(ops) => {
                    for (name, err) in &ops {
                        println!("[CUDA-PASS] {name:<22} max_abs={err:.2e}");
                    }
                    format!("PASS (live CUDA: {}/{} ops)", ops.len(), ops.len())
                }
                Err(oktin_cuda::CudaError::DeviceUnavailable) => "no-device".to_string(),
                Err(e) => {
                    cuda_failed = true;
                    format!("FAIL ({e})")
                }
            }
        } else {
            "not-compiled".to_string()
        };
        let mut rocm_failed = false;
        let rocm_status = if cfg!(feature = "rocm") {
            match oktin_rocm::run_live_hip_parity() {
                Ok(ops) => {
                    for (name, err) in &ops {
                        println!("[HIP-PASS] {name:<22} max_abs={err:.2e}");
                    }
                    format!("PASS (live HIP: {}/{} ops)", ops.len(), ops.len())
                }
                Err(oktin_rocm::RocmError::NoDeviceFound) => "no-device".to_string(),
                Err(e) => {
                    rocm_failed = true;
                    format!("FAIL ({e})")
                }
            }
        } else {
            "not-compiled".to_string()
        };
        let mut vulkan_failed = false;
        let vulkan_status = if cfg!(feature = "vulkan") {
            match oktin_vulkan::run_live_vulkan_parity() {
                Ok(ops) => {
                    for (name, err) in &ops {
                        println!("[VULKAN-PASS] {name:<22} max_abs={err:.2e}");
                    }
                    format!("PASS (live Vulkan: {}/{} ops)", ops.len(), ops.len())
                }
                Err(oktin_vulkan::VulkanError::NoDeviceFound)
                | Err(oktin_vulkan::VulkanError::LoaderError(_)) => "no-device".to_string(),
                Err(e) => {
                    vulkan_failed = true;
                    format!("FAIL ({e})")
                }
            }
        } else {
            "not-compiled".to_string()
        };
        println!(
            "Backends probed: cpu={} cuda={} rocm={} metal={} vulkan={}",
            if cpu_simd_failed == 0 {
                format!("PASS (live SIMD: {cpu_simd_passed}/{})", cpu_simd.len())
            } else {
                format!("FAIL (live SIMD: {cpu_simd_passed}/{})", cpu_simd.len())
            },
            cuda_status,
            rocm_status,
            if cfg!(feature = "metal") {
                "compiled"
            } else {
                "not-compiled"
            },
            vulkan_status
        );
        if cuda_failed || rocm_failed || vulkan_failed {
            let gpu_fail_count =
                usize::from(cuda_failed) + usize::from(rocm_failed) + usize::from(vulkan_failed);
            let total_failed = failed + gpu_fail_count;
            println!(
                "SUMMARY: passed={passed}/{} failed={total_failed} (GPU live parity failed)",
                reports.len()
            );
            process::exit(1);
        }
    }
    println!("SUMMARY: passed={passed}/{} failed={failed}", reports.len());
    if failed > 0 {
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::run_live_cpu_simd_parity;

    #[test]
    fn test_live_cpu_simd_parity_all_pass() {
        let results = run_live_cpu_simd_parity();
        assert_eq!(results.len(), 4);
        for (name, err, ok) in results {
            assert!(ok, "live CPU SIMD parity failed for {name}: max_abs={err}");
        }
    }
}
