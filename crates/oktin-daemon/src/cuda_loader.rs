#[cfg(feature = "cuda")]
use oktin_cuda::resident::{
    DeviceBuf, DeviceWeight, ResidentConfig, ResidentCudaEngine, ResidentLayerWeights,
};
#[cfg(feature = "cuda")]
use oktin_loader::{AdviceHint, ModelFormatLoader, TensorDtype};

#[cfg(feature = "cuda")]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

#[cfg(feature = "cuda")]
fn to_bf16_bytes<'a>(
    name: &str,
    dtype: TensorDtype,
    raw: &'a [u8],
) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    match dtype {
        TensorDtype::BF16 => Ok(std::borrow::Cow::Borrowed(raw)),
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd F16 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len());
            for chunk in raw.as_chunks::<2>().0 {
                let f = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                let bf = oktin_cuda::resident::f32_to_bf16_bits(f);
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Ok(std::borrow::Cow::Owned(out))
        }
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(format!(
                    "tensor '{name}' has invalid F32 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.as_chunks::<4>().0 {
                let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let bf = oktin_cuda::resident::f32_to_bf16_bits(f);
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Ok(std::borrow::Cow::Owned(out))
        }
        other => Err(format!(
            "unsupported tensor dtype '{other:?}' for '{name}' on CUDA backend (expected BF16, F16, or F32)"
        )),
    }
}

#[cfg(feature = "cuda")]
pub fn load_resident_cuda_with_kv_quant(
    loader: &dyn ModelFormatLoader,
    max_seq: usize,
    use_q4: bool,
    gpu_layer_limit: Option<usize>,
    kv_quant: oktin_protocol::KvMode,
) -> Result<ResidentCudaEngine, String> {
    load_resident_cuda_with_options(loader, max_seq, use_q4, gpu_layer_limit, kv_quant, None)
}

#[cfg(feature = "cuda")]
pub fn load_resident_cuda_with_options(
    loader: &dyn ModelFormatLoader,
    max_seq: usize,
    use_q4: bool,
    gpu_layer_limit: Option<usize>,
    kv_quant: oktin_protocol::KvMode,
    cache_tag: Option<&str>,
) -> Result<ResidentCudaEngine, String> {
    load_resident_cuda_with_options_and_label(
        loader,
        max_seq,
        use_q4,
        gpu_layer_limit,
        kv_quant,
        cache_tag,
        "GPU",
    )
}

#[cfg(feature = "cuda")]
pub fn load_resident_cuda_with_options_and_label(
    loader: &dyn ModelFormatLoader,
    max_seq: usize,
    use_q4: bool,
    gpu_layer_limit: Option<usize>,
    kv_quant: oktin_protocol::KvMode,
    cache_tag: Option<&str>,
    gpu_progress_label: &'static str,
) -> Result<ResidentCudaEngine, String> {
    use oktin_loader::q4_cache::{
        AsyncQ4CacheWriter, Q4CacheEntry, Q4CacheMetadata, Q4CacheMmap, compute_fingerprint,
        default_q4_cache_dir,
    };

    let quant_policy = crate::cold_load::QuantDevicePolicy::from_env()?;
    let t_load_start = std::time::Instant::now();
    let timings = std::cell::RefCell::new(oktin_core::cpu_engine::LoadPhaseTimings::default());
    let entries = loader.tensor_entries();
    let meta = loader.metadata();
    let n_layers = meta.layer_count as usize;
    let gpu_layers = gpu_layer_limit.unwrap_or(n_layers).min(n_layers);
    let total_tensor_bytes: u64 = entries.iter().map(|e| e.byte_len as u64).sum();
    // Device-agnostic cache key: GPU IEEE-754 Q4_G64 is bit-exact with CPU oktin-quant,
    // so existing `.oktin` caches, CPU, Hybrid, and CUDA loads share one file seamlessly.
    let cache_fp = cache_tag
        .filter(|_| use_q4)
        .map(|tag| compute_fingerprint(tag, total_tensor_bytes, entries.len() as u32));
    let cache_path = cache_fp.map(|fp| default_q4_cache_dir().join(format!("{fp:016x}.oktin")));
    let verify_cache = std::env::var("OKTIN_VERIFY_CACHE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let q4_cache = match (cache_fp, cache_path.as_ref()) {
        (Some(fp), Some(path)) if path.is_file() => {
            Q4CacheMmap::open_with_options(path, fp, verify_cache).ok()
        }
        _ => None,
    };
    let cache_writer: std::cell::RefCell<Option<AsyncQ4CacheWriter>> =
        std::cell::RefCell::new(match (cache_fp, cache_path.as_ref(), q4_cache.is_none()) {
            (Some(fp), Some(path), true) => {
                AsyncQ4CacheWriter::create(path, fp, Q4CacheMetadata::default()).ok()
            }
            _ => None,
        });

    let max_tensor_bf16_bytes: u64 = entries
        .iter()
        .filter(|e| e.shape.len() == 2)
        .map(|e| {
            (e.shape[0] as u64)
                .saturating_mul(e.shape[1] as u64)
                .saturating_mul(2)
        })
        .max()
        .unwrap_or(0);
    let sm_version = oktin_cuda::resident::cuda_sm_version()
        .ok()
        .filter(|&(maj, min)| maj >= 0 && min >= 0)
        .map(|(maj, min)| (maj as u32) * 10 + (min as u32))
        .unwrap_or(0);
    let free_vram_bytes = oktin_cuda::resident::cuda_current_device_free_vram_bytes().unwrap_or(0);
    let est_head_dim = meta.head_dim.unwrap_or_else(|| {
        (meta.hidden_size as usize)
            .checked_div((meta.num_attention_heads as usize).max(1))
            .unwrap_or(128)
            .max(1)
    }) as u64;
    let kv_elems = (max_seq as u64)
        .saturating_mul(meta.num_key_value_heads.max(1) as u64)
        .saturating_mul(est_head_dim)
        .saturating_mul(gpu_layers as u64);
    let est_kv_bytes: u64 = match kv_quant {
        oktin_protocol::KvMode::Bf16 => kv_elems.saturating_mul(4),
        oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => kv_elems.saturating_mul(2),
        oktin_protocol::KvMode::K8V4
        | oktin_protocol::KvMode::Turbo
        | oktin_protocol::KvMode::Affine4 => kv_elems.saturating_mul(3) / 2,
    };
    // Estimate GPU-resident Q4_G64 + BF16 scale footprint (17/64 of BF16-equivalent 2D bytes
    // scaled by GPU layer fraction, plus resident embed/lm_head headroom).
    let total_bf16_equiv_2d: u64 = entries
        .iter()
        .filter(|e| e.shape.len() == 2)
        .map(|e| {
            (e.shape[0] as u64)
                .saturating_mul(e.shape[1] as u64)
                .saturating_mul(2)
        })
        .sum();
    let gpu_frac_num = (gpu_layers as u64).min(n_layers.max(1) as u64);
    let gpu_frac_den = n_layers.max(1) as u64;
    let est_model_q4_bytes =
        total_bf16_equiv_2d.saturating_mul(17) / 64 * gpu_frac_num / gpu_frac_den;
    let est_prefill_scratch_bytes = (meta.hidden_size as u64)
        .saturating_mul(256)
        .saturating_mul(16)
        .max(64 * 1024 * 1024);

    // Fail-closed hybrid VRAM admission for Qwen4-MoE (weights + full-attn KV + GDN + QSA + PLE
    // + 1 GiB scratch + 1024 MiB safety margin per qwen4_moe_design_doc.md).
    if oktin_loader::arch::ModelArch::from_model_type(&meta.model_type)
        == oktin_loader::arch::ModelArch::Qwen4Moe
    {
        #[cfg(feature = "qwen4-cuda")]
        {
            let la = meta.linear_attention.as_ref();
            let num_full = if !meta.layer_types.is_empty() {
                meta.layer_types
                    .iter()
                    .filter(|t| t.eq_ignore_ascii_case("full_attention"))
                    .count()
            } else if let Some(interval) = la.map(|c| c.full_attention_interval).filter(|&v| v > 0)
            {
                n_layers / interval
            } else {
                return Err(
                "qwen4_missing_layer_types: layer_types and full_attention_interval are both unset"
                    .to_string(),
            );
            };
            if num_full == 0 {
                return Err(
                    "qwen4_invalid_layer_types: zero full_attention layers found".to_string(),
                );
            }
            let num_gdn = n_layers.saturating_sub(num_full);
            let full_head_dim = meta.head_dim.filter(|&d| d > 0).unwrap_or(256);
            let gdn_k_heads = la.map(|c| c.num_key_heads).filter(|&v| v > 0).unwrap_or(16);
            let gdn_v_heads = la
                .map(|c| c.num_value_heads)
                .filter(|&v| v > 0)
                .unwrap_or(32);
            let gdn_k_dim = la.map(|c| c.key_head_dim).filter(|&v| v > 0).unwrap_or(128);
            let gdn_v_dim = la
                .map(|c| c.value_head_dim)
                .filter(|&v| v > 0)
                .unwrap_or(128);
            let gdn_conv_dim = 2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim;
            let gdn_conv_kernel = la
                .map(|c| c.conv_kernel_dim)
                .filter(|&v| v > 0)
                .unwrap_or(4);
            let indexer_head_dim = if meta.indexer_head_dim > 0 {
                meta.indexer_head_dim
            } else {
                128
            };
            let indexer_compress_ratio = if meta.indexer_compress_ratio > 0 {
                meta.indexer_compress_ratio
            } else {
                4
            };
            let hc_count = if meta.hc_count > 0 { meta.hc_count } else { 4 };
            let ple_conv_kernel = if meta.ple_conv_kernel_size > 0 {
                meta.ple_conv_kernel_size
            } else {
                4
            };
            const QWEN4_PLE_CONV_DILATION: usize = 3;

            // Include 2D and 3D text tensors while skipping vision, MTP, and host-mmap'd PLE shards.
            // Keep embed_tokens in BF16 (unscaled by gpu_frac); quantize remaining layers at 17/64.
            let mut embed_bf16_bytes = 0u64;
            let mut quantizable_bf16_bytes = 0u64;
            for e in entries {
                if oktin_loader::q4_cache::is_qwen4_skipped_cache_tensor(&e.name) {
                    continue;
                }
                if e.shape.len() != 2 && e.shape.len() != 3 {
                    continue;
                }
                let elem_count: u64 = e
                    .shape
                    .iter()
                    .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
                let bf16_bytes = elem_count.saturating_mul(2);
                if e.name.ends_with("embed_tokens.weight") {
                    embed_bf16_bytes = embed_bf16_bytes.saturating_add(bf16_bytes);
                } else {
                    quantizable_bf16_bytes = quantizable_bf16_bytes.saturating_add(bf16_bytes);
                }
            }
            let qwen4_weights_bytes = embed_bf16_bytes.saturating_add(
                quantizable_bf16_bytes.saturating_mul(17) / 64 * gpu_frac_num / gpu_frac_den,
            );

            // Approximate KV bytes per element: Bf16=2, Q8/Affine8=1 (+scale overhead below),
            // K8V4/Turbo/Affine4 conservatively use 1 (~0.75 actual).
            let kv_bpe = match kv_quant {
                oktin_protocol::KvMode::Bf16 => 2usize,
                _ => 1usize,
            };
            let layout = oktin_cuda::resident::Qwen4HybridVramLayout::compute(
                num_full,
                num_gdn,
                max_seq,
                meta.num_key_value_heads.max(1) as usize,
                full_head_dim,
                kv_bpe,
                indexer_head_dim,
                indexer_compress_ratio,
                gdn_v_heads,
                gdn_k_dim,
                gdn_v_dim,
                gdn_conv_dim,
                gdn_conv_kernel,
                hc_count,
                meta.hidden_size.max(1) as usize,
                ple_conv_kernel,
                QWEN4_PLE_CONV_DILATION,
                1024 * 1024 * 1024,
            );
            // Add BF16 group-64 scale overhead (~3.125%) for 8-bit KV modes.
            let kv_scale_bytes = match kv_quant {
                oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
                    layout.full_attn_kv_bytes.div_ceil(32)
                }
                _ => 0u64,
            };
            let required_bytes = qwen4_weights_bytes
                .saturating_add(layout.full_attn_kv_bytes)
                .saturating_add(kv_scale_bytes)
                .saturating_add(layout.qsa_indexer_bytes)
                .saturating_add(layout.gdn_state_bytes)
                .saturating_add(layout.ple_state_bytes)
                .saturating_add(layout.scratch_bytes);
            // Round required up and free down for strict fail-closed admission.
            let required_mb = required_bytes.div_ceil(1024 * 1024);
            let free_mb = free_vram_bytes / (1024 * 1024);
            if free_mb < required_mb.saturating_add(1024) {
                return Err(format!(
                    "vram_insufficient_for_resident_qwen4: free={free_mb} MiB < required={required_mb} MiB + 1024 MiB margin"
                ));
            }
            return load_qwen4_moe_resident(
                &loader,
                entries,
                &meta,
                kv_quant,
                max_seq,
                n_layers,
                num_full,
                num_gdn,
                full_head_dim,
                gdn_k_heads,
                gdn_v_heads,
                gdn_k_dim,
                gdn_v_dim,
                gdn_conv_dim,
                gdn_conv_kernel,
                indexer_head_dim,
                indexer_compress_ratio,
                hc_count,
                ple_conv_kernel,
                QWEN4_PLE_CONV_DILATION,
                t_load_start,
            );
        }
        #[cfg(not(feature = "qwen4-cuda"))]
        {
            let _ = (
                &meta,
                kv_quant,
                gpu_frac_num,
                gpu_frac_den,
                max_seq,
                n_layers,
                free_vram_bytes,
            );
            return Err(
                "qwen4_cuda_feature_disabled: rebuild with --features qwen4-cuda".to_string(),
            );
        }
    }
    // Warm `.oktin` cache hits require no quantization staging buffers; only admit on cold loads.
    let quant_backend = std::cell::Cell::new(if use_q4 && q4_cache.is_none() {
        crate::cold_load::admit_gpu_quantization(
            crate::cold_load::QuantAdmissionInput {
                cuda_available: sm_version > 0,
                sm_version,
                free_vram_bytes,
                model_q4_bytes: est_model_q4_bytes,
                kv_cache_bytes: est_kv_bytes,
                prefill_scratch_bytes: est_prefill_scratch_bytes,
                max_tensor_bf16_bytes,
                max_tensor_q4_bytes: max_tensor_bf16_bytes / 4,
                max_scales_bytes: max_tensor_bf16_bytes / 64,
            },
            quant_policy,
        )?
    } else {
        crate::cold_load::QuantBackend::Cpu
    });

    let find = |candidates: &[&str]| -> Result<&oktin_loader::TensorEntry, String> {
        for c in candidates {
            if let Some(e) = entries.iter().find(|e| e.name == *c) {
                return Ok(e);
            }
        }
        Err(format!("missing tensor: {}", candidates.join(", ")))
    };

    // Declare GPU weight containers *before* `uploader` so Rust's LIFO drop order
    // guarantees `PinnedH2DUploader::drop` syncs the upload stream before any `DeviceBuf`
    // is freed on an early `?` error path.
    let embed_w_slot: Option<DeviceWeight>;
    let final_norm_w_slot: Option<DeviceBuf>;
    let lm_head_w_slot: Option<DeviceWeight>;
    let score_head_slot: Option<(DeviceWeight, usize)>;
    // Only prefetch raw SafeTensors on cold loads; warm `.oktin` cache hits skip raw weights.
    let advise_safetensors = q4_cache.is_none() && !oktin_loader::release_weights_enabled();
    let layer_tensors = if advise_safetensors {
        oktin_core::cpu_engine::index_tensors_by_layer(entries, n_layers)
    } else {
        Vec::new()
    };
    let mut layers: Vec<ResidentLayerWeights> = Vec::with_capacity(gpu_layers);
    let (
        hidden,
        vocab,
        rms_eps,
        rope_theta,
        q_dim,
        kv_dim,
        num_heads,
        num_kv_heads,
        head_dim,
        inter_dim,
    ) = {
        let uploader = std::cell::RefCell::new(oktin_cuda::resident::PinnedH2DUploader::new().ok());
        let do_upload_bytes = |data: &[u8]| -> Result<DeviceBuf, oktin_cuda::CudaError> {
            if let Some(u) = uploader.borrow_mut().as_mut() {
                u.upload_bytes(data)
            } else {
                DeviceBuf::upload_bytes(data)
            }
        };
        let do_upload_bf16 = |data: &[u8]| -> Result<DeviceWeight, oktin_cuda::CudaError> {
            if let Some(u) = uploader.borrow_mut().as_mut() {
                u.upload_bf16(data)
            } else {
                DeviceWeight::upload_bf16(data)
            }
        };
        let do_upload_q4 =
            |packed: &[u8], scales: &[u8]| -> Result<DeviceWeight, oktin_cuda::CudaError> {
                if let Some(u) = uploader.borrow_mut().as_mut() {
                    u.upload_q4_raw(packed, scales)
                } else {
                    DeviceWeight::upload_q4_raw(packed, scales)
                }
            };

        let upload_buf = |name_candidates: &[&str]| -> Result<DeviceBuf, String> {
            let e = find(name_candidates)?;
            let t_read = std::time::Instant::now();
            let bytes = loader
                .weights_slice(&e.name)
                .map_err(|err| format!("read {}: {err}", e.name))?;
            let bf16 = to_bf16_bytes(&e.name, e.dtype, bytes)?;
            timings.borrow_mut().mmap_read += t_read.elapsed();
            let t_up = std::time::Instant::now();
            let res = do_upload_bytes(&bf16).map_err(|err| format!("upload {}: {err}", e.name));
            timings.borrow_mut().h2d_upload += t_up.elapsed();
            let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
            res
        };

        let progress_writer = crate::progress::ProgressWriter::from_env_stderr();
        let staging = std::cell::RefCell::new(oktin_cuda::resident::Q4UploadStaging::default());
        let gpu_quantizer = std::cell::RefCell::new(oktin_cuda::resident::GpuQ4Quantizer::new());
        let quantize_and_upload_2d = |logical_name: &str,
                                      bf16: &[u8],
                                      out_dim: usize,
                                      in_dim: usize,
                                      advise_name: Option<&str>|
         -> Result<DeviceWeight, String> {
            let mut st = staging.borrow_mut();
            let need_cache = cache_writer.borrow().is_some();
            if quant_backend.get() == crate::cold_load::QuantBackend::Gpu
                && in_dim.is_multiple_of(64)
            {
                let t_q = std::time::Instant::now();
                let gpu_res = gpu_quantizer.borrow_mut().quantize_bf16_to_device_weight(
                    bf16,
                    out_dim,
                    in_dim,
                    need_cache.then_some(&mut *st),
                );
                timings.borrow_mut().quantize += t_q.elapsed();
                match gpu_res {
                    Ok(weight) => {
                        if let Some(name) = advise_name {
                            let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
                        }
                        if need_cache {
                            let mut cw = cache_writer.borrow_mut();
                            if let Some(writer) = cw.as_mut() {
                                let t_cw = std::time::Instant::now();
                                let res = writer.write_entry(&Q4CacheEntry {
                                    name: logical_name,
                                    out_dim,
                                    in_dim,
                                    q4_data: &st.packed,
                                    scales_bf16: &st.scales_bf16,
                                });
                                timings.borrow_mut().cache_write += t_cw.elapsed();
                                if let Err(err) = res {
                                    progress_writer.clear_for_signal();
                                    oktin_protocol::oktin_log!(
                                        oktin_protocol::LogLevel::Warn,
                                        "oktin-daemon",
                                        "q4_cache_write_failed",
                                        "Disabling Q4 cache writer after write error on {logical_name}: {err}"
                                    );
                                    *cw = None;
                                }
                            }
                        }
                        return Ok(weight);
                    }
                    Err(err) => {
                        gpu_quantizer.borrow_mut().clear_staging();
                        if quant_policy == crate::cold_load::QuantDevicePolicy::Gpu {
                            return Err(format!(
                                "OKTIN_QUANT_DEVICE=gpu quantization failed on {logical_name}: {err}"
                            ));
                        }
                        // Auto policy: free staging VRAM immediately, latch CPU fallback, and warn once.
                        quant_backend.set(crate::cold_load::QuantBackend::Cpu);
                        progress_writer.clear_for_signal();
                        oktin_protocol::oktin_log!(
                            oktin_protocol::LogLevel::Warn,
                            "oktin-daemon",
                            "gpu_quant_fallback_cpu",
                            "GPU quantization failed on {logical_name} ({err}); releasing staging VRAM and falling back to CPU quantization"
                        );
                    }
                }
            }
            let t_q = std::time::Instant::now();
            let quantized =
                oktin_cuda::resident::quantize_bf16_to_q4_g64_into(bf16, out_dim, in_dim, &mut st);
            timings.borrow_mut().quantize += t_q.elapsed();
            if quantized {
                if let Some(name) = advise_name {
                    let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
                }
                let t_up = std::time::Instant::now();
                let uploaded = do_upload_q4(&st.packed, &st.scales_bf16)
                    .map_err(|err| format!("upload q4 {logical_name}: {err}"));
                timings.borrow_mut().h2d_upload += t_up.elapsed();
                if uploaded.is_ok() {
                    let mut cw = cache_writer.borrow_mut();
                    if let Some(writer) = cw.as_mut() {
                        let t_cw = std::time::Instant::now();
                        let res = writer.write_entry(&Q4CacheEntry {
                            name: logical_name,
                            out_dim,
                            in_dim,
                            q4_data: &st.packed,
                            scales_bf16: &st.scales_bf16,
                        });
                        timings.borrow_mut().cache_write += t_cw.elapsed();
                        if let Err(err) = res {
                            progress_writer.clear_for_signal();
                            oktin_protocol::oktin_log!(
                                oktin_protocol::LogLevel::Warn,
                                "oktin-daemon",
                                "q4_cache_write_failed",
                                "Disabling Q4 cache writer after write error on {logical_name}: {err}"
                            );
                            *cw = None;
                        }
                    }
                }
                uploaded
            } else {
                let t_up = std::time::Instant::now();
                let uploaded = do_upload_bf16(bf16)
                    .map_err(|err| format!("upload bf16 {logical_name}: {err}"));
                timings.borrow_mut().h2d_upload += t_up.elapsed();
                if let Some(name) = advise_name {
                    let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
                }
                uploaded
            }
        };

        let upload_weight = |name_candidates: &[&str]| -> Result<DeviceWeight, String> {
            let e = find(name_candidates)?;
            if use_q4
                && e.shape.len() == 2
                && let Some(ref cache) = q4_cache
            {
                let t_hit = std::time::Instant::now();
                let hit = cache
                    .get(&e.name)
                    .filter(|(od, id, _, _)| *od == e.shape[0] && *id == e.shape[1]);
                timings.borrow_mut().mmap_read += t_hit.elapsed();
                if let Some((_, _, q4, scales)) = hit {
                    let t_up = std::time::Instant::now();
                    let res = do_upload_q4(q4, scales)
                        .map_err(|err| format!("upload cached q4 {}: {err}", e.name));
                    {
                        let mut lt = timings.borrow_mut();
                        lt.h2d_upload += t_up.elapsed();
                        lt.cache_hits += 1;
                    }
                    cache.advise_dont_need(&e.name);
                    return res;
                }
                timings.borrow_mut().cache_misses += 1;
            }
            let t_read = std::time::Instant::now();
            let bytes = loader
                .weights_slice(&e.name)
                .map_err(|err| format!("read {}: {err}", e.name))?;
            let bf16 = to_bf16_bytes(&e.name, e.dtype, bytes)?;
            timings.borrow_mut().mmap_read += t_read.elapsed();
            if use_q4 && e.shape.len() == 2 {
                quantize_and_upload_2d(&e.name, &bf16, e.shape[0], e.shape[1], Some(&e.name))
            } else {
                let t_up = std::time::Instant::now();
                let uploaded =
                    do_upload_bf16(&bf16).map_err(|err| format!("upload bf16 {}: {err}", e.name));
                timings.borrow_mut().h2d_upload += t_up.elapsed();
                let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
                uploaded
            }
        };

        let upload_opt_buf = |name: &str| -> Result<Option<DeviceBuf>, String> {
            if let Some(e) = entries.iter().find(|e| e.name == name) {
                let bytes = loader
                    .weights_slice(name)
                    .map_err(|err| format!("read {name}: {err}"))?;
                let bf16 = to_bf16_bytes(name, e.dtype, bytes)?;
                let res = do_upload_bytes(&bf16).map_err(|err| format!("upload {name}: {err}"));
                let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
                Ok(Some(res?))
            } else {
                Ok(None)
            }
        };

        let hidden = meta.hidden_size as usize;
        let vocab = meta.vocab_size as usize;
        let rms_eps = if meta.rms_norm_eps > 0.0 {
            meta.rms_norm_eps
        } else {
            1e-6
        };
        let rope_theta = if meta.rope_theta > 0.0 {
            meta.rope_theta
        } else {
            1_000_000.0
        };

        let upload_weight_slice = |logical_name: &str,
                                   bf16: &[u8],
                                   out_dim: usize,
                                   in_dim: usize|
         -> Result<DeviceWeight, String> {
            if use_q4 && let Some(ref cache) = q4_cache {
                let t_hit = std::time::Instant::now();
                let hit = cache
                    .get(logical_name)
                    .filter(|(od, id, _, _)| *od == out_dim && *id == in_dim);
                timings.borrow_mut().mmap_read += t_hit.elapsed();
                if let Some((_, _, q4, scales)) = hit {
                    let t_up = std::time::Instant::now();
                    let res = do_upload_q4(q4, scales)
                        .map_err(|err| format!("upload cached q4 {logical_name}: {err}"));
                    {
                        let mut lt = timings.borrow_mut();
                        lt.h2d_upload += t_up.elapsed();
                        lt.cache_hits += 1;
                    }
                    cache.advise_dont_need(logical_name);
                    return res;
                }
                timings.borrow_mut().cache_misses += 1;
            }
            if use_q4 {
                return quantize_and_upload_2d(logical_name, bf16, out_dim, in_dim, None);
            }
            let t_up = std::time::Instant::now();
            let uploaded =
                do_upload_bf16(bf16).map_err(|err| format!("upload bf16 {logical_name}: {err}"));
            timings.borrow_mut().h2d_upload += t_up.elapsed();
            uploaded
        };

        let layer_prefix = if entries.iter().any(|e| e.name.starts_with("model.layers.")) {
            "model.layers."
        } else {
            "layers."
        };
        let shape0_opt = |name: &str| -> Option<usize> {
            entries
                .iter()
                .find(|e| e.name == name)
                .and_then(|e| e.shape.first().copied())
        };
        let (q_dim, kv_dim, num_heads, num_kv_heads, head_dim) = if let (Some(qd), Some(kvd)) = (
            shape0_opt(&format!("{layer_prefix}0.self_attn.q_proj.weight")),
            shape0_opt(&format!("{layer_prefix}0.self_attn.k_proj.weight")),
        ) {
            let nh = if meta.num_attention_heads > 0 {
                meta.num_attention_heads as usize
            } else {
                (qd / 128).max(1)
            };
            let hd = meta.head_dim.unwrap_or((qd / nh).max(1));
            let nkv = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as usize
            } else {
                (kvd / hd).max(1)
            };
            (qd, kvd, nh, nkv, hd)
        } else if let Some(qkv_rows) =
            shape0_opt(&format!("{layer_prefix}0.self_attn.qkv_proj.weight"))
        {
            let nh = meta.num_attention_heads as usize;
            if nh == 0 {
                return Err("missing num_attention_heads for fused qkv_proj".to_string());
            }
            let nkv = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as usize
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
        let inter_dim = if let Some(id) =
            shape0_opt(&format!("{layer_prefix}0.mlp.gate_proj.weight"))
        {
            id
        } else if let Some(gu) = shape0_opt(&format!("{layer_prefix}0.mlp.gate_up_proj.weight")) {
            if !gu.is_multiple_of(2) {
                return Err(format!("fused gate_up_proj has odd row count: {gu}"));
            }
            gu / 2
        } else {
            return Err(format!(
                "missing tensor: {layer_prefix}0.mlp.gate_proj.weight (or gate_up_proj.weight)"
            ));
        };

        embed_w_slot = Some(upload_weight(&[
            "model.embed_tokens.weight",
            "embed_tokens.weight",
        ])?);
        final_norm_w_slot = Some(upload_buf(&["model.norm.weight", "norm.weight"])?);
        lm_head_w_slot = if entries.iter().any(|e| e.name == "lm_head.weight") {
            Some(upload_weight(&["lm_head.weight"])?)
        } else {
            None
        };
        score_head_slot = [
            "score.weight",
            "classifier.weight",
            "classifier.out_proj.weight",
            "model.score.weight",
            "model.classifier.weight",
        ]
        .iter()
        .find_map(|c| entries.iter().find(|e| e.name == *c))
        .and_then(|e| {
            if e.shape.len() != 2 || e.shape[0] == 0 || e.shape[1] != hidden {
                return None;
            }
            let out_dim = e.shape[0];
            upload_weight(&[e.name.as_str()]).ok().map(|w| (w, out_dim))
        });

        // Release large embed_tokens/lm_head BF16 staging buffer before uploading transformer
        // layers so peak VRAM stays bounded to a single layer's largest projection.
        gpu_quantizer.borrow_mut().clear_staging();

        if advise_safetensors && n_layers > 0 {
            oktin_core::cpu_engine::advise_layer_slice_willneed(loader, &layer_tensors[0]);
        }
        let mut gpu_progress = (gpu_layers > 0).then(|| {
            progress_writer.bar(
                format!("Loading {gpu_progress_label}"),
                Some(gpu_layers as u64),
                "layer",
            )
        });
        for l in 0..gpu_layers {
            // Overlap OS page-cache readahead for layer l+1 with quantization / H2D upload of layer l.
            if advise_safetensors && l + 1 < n_layers {
                oktin_core::cpu_engine::advise_layer_slice_willneed(loader, &layer_tensors[l + 1]);
            }
            let lp = format!("{layer_prefix}{l}.");
            let q_name = format!("{lp}self_attn.q_proj.weight");
            let (q_w, q_b, k_w, k_b, v_w, v_b) = if entries.iter().any(|e| e.name == q_name) {
                (
                    upload_weight(&[&q_name])?,
                    upload_opt_buf(&format!("{lp}self_attn.q_proj.bias"))?,
                    upload_weight(&[&format!("{lp}self_attn.k_proj.weight")])?,
                    upload_opt_buf(&format!("{lp}self_attn.k_proj.bias"))?,
                    upload_weight(&[&format!("{lp}self_attn.v_proj.weight")])?,
                    upload_opt_buf(&format!("{lp}self_attn.v_proj.bias"))?,
                )
            } else {
                // Phi-3 / Phi-4-mini fused `qkv_proj` split-on-load into canonical logical Q/K/V weights.
                let fused_name = format!("{lp}self_attn.qkv_proj.weight");
                let fe = find(&[&fused_name])?;
                let raw = loader
                    .weights_slice(&fe.name)
                    .map_err(|err| format!("read {}: {err}", fe.name))?;
                let bf16 = to_bf16_bytes(&fe.name, fe.dtype, raw)?;
                let row_b = hidden * 2;
                let q_slice = &bf16[0..q_dim * row_b];
                let k_slice = &bf16[q_dim * row_b..(q_dim + kv_dim) * row_b];
                let v_slice = &bf16[(q_dim + kv_dim) * row_b..(q_dim + 2 * kv_dim) * row_b];
                let qw = upload_weight_slice(&q_name, q_slice, q_dim, hidden)?;
                let kw = upload_weight_slice(
                    &format!("{lp}self_attn.k_proj.weight"),
                    k_slice,
                    kv_dim,
                    hidden,
                )?;
                let vw = upload_weight_slice(
                    &format!("{lp}self_attn.v_proj.weight"),
                    v_slice,
                    kv_dim,
                    hidden,
                )?;
                let (qb, kb, vb) = if let Some(be) = entries
                    .iter()
                    .find(|e| e.name == format!("{lp}self_attn.qkv_proj.bias"))
                {
                    let braw = loader
                        .weights_slice(&be.name)
                        .map_err(|err| format!("read {}: {err}", be.name))?;
                    let bbf16 = to_bf16_bytes(&be.name, be.dtype, braw)?;
                    let b_q = &bbf16[0..q_dim * 2];
                    let b_k = &bbf16[q_dim * 2..(q_dim + kv_dim) * 2];
                    let b_v = &bbf16[(q_dim + kv_dim) * 2..(q_dim + 2 * kv_dim) * 2];
                    let bias = (
                        Some(do_upload_bytes(b_q).map_err(|e| e.to_string())?),
                        Some(do_upload_bytes(b_k).map_err(|e| e.to_string())?),
                        Some(do_upload_bytes(b_v).map_err(|e| e.to_string())?),
                    );
                    let _ = loader.advise_tensor(&be.name, AdviceHint::DontNeed);
                    bias
                } else {
                    (None, None, None)
                };
                let _ = loader.advise_tensor(&fe.name, AdviceHint::DontNeed);
                (qw, qb, kw, kb, vw, vb)
            };

            let gate_name = format!("{lp}mlp.gate_proj.weight");
            let (gate_w, up_w) = if entries.iter().any(|e| e.name == gate_name) {
                (
                    upload_weight(&[&gate_name])?,
                    upload_weight(&[&format!("{lp}mlp.up_proj.weight")])?,
                )
            } else {
                // Phi-3 / Phi-4-mini fused `gate_up_proj` split-on-load into canonical logical gate/up.
                let fused_name = format!("{lp}mlp.gate_up_proj.weight");
                let fe = find(&[&fused_name])?;
                let raw = loader
                    .weights_slice(&fe.name)
                    .map_err(|err| format!("read {}: {err}", fe.name))?;
                let bf16 = to_bf16_bytes(&fe.name, fe.dtype, raw)?;
                let mid = inter_dim * hidden * 2;
                let gw = upload_weight_slice(&gate_name, &bf16[..mid], inter_dim, hidden)?;
                let uw = upload_weight_slice(
                    &format!("{lp}mlp.up_proj.weight"),
                    &bf16[mid..],
                    inter_dim,
                    hidden,
                )?;
                let _ = loader.advise_tensor(&fe.name, AdviceHint::DontNeed);
                (gw, uw)
            };

            layers.push(ResidentLayerWeights {
                in_norm: upload_buf(&[&format!("{lp}input_layernorm.weight")])?,
                q_w,
                q_b,
                q_norm: upload_opt_buf(&format!("{lp}self_attn.q_norm.weight"))?,
                k_w,
                k_b,
                k_norm: upload_opt_buf(&format!("{lp}self_attn.k_norm.weight"))?,
                v_w,
                v_b,
                o_w: upload_weight(&[&format!("{lp}self_attn.o_proj.weight")])?,
                post_norm: upload_buf(&[&format!("{lp}post_attention_layernorm.weight")])?,
                gate_w,
                up_w,
                down_w: upload_weight(&[&format!("{lp}mlp.down_proj.weight")])?,
            });
            if let Some(bar) = gpu_progress.as_mut() {
                bar.set((l + 1) as u64);
            }
        }
        if let Some(bar) = gpu_progress.as_mut() {
            bar.finish();
        }
        gpu_quantizer.borrow_mut().clear_staging();
        // Synchronize all queued pinned H2D transfers and release the 32 MiB pinned staging pool
        // immediately after GPU weights finish uploading (and before CPU layers or engine init).
        if let Some(mut u) = uploader.into_inner() {
            u.sync()
                .map_err(|err| format!("pinned H2D upload sync failed: {err}"))?;
        }
        (
            hidden,
            vocab,
            rms_eps,
            rope_theta,
            q_dim,
            kv_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            inter_dim,
        )
    };
    let embed_w = embed_w_slot.ok_or_else(|| "missing embed_tokens weight".to_string())?;
    let final_norm_w = final_norm_w_slot.ok_or_else(|| "missing final norm weight".to_string())?;
    let lm_head_w = lm_head_w_slot;
    let score_head = score_head_slot;

    let mut cpu_layers = Vec::with_capacity(n_layers.saturating_sub(gpu_layers));
    {
        let mut writer_guard = cache_writer.borrow_mut();
        let cpu_total = n_layers.saturating_sub(gpu_layers);
        let cpu_progress_writer = crate::progress::ProgressWriter::from_env_stderr();
        let mut cpu_progress = (cpu_total > 0)
            .then(|| cpu_progress_writer.bar("Loading CPU", Some(cpu_total as u64), "layer"));
        for l in gpu_layers..n_layers {
            oktin_hw::check_load_headroom(l, n_layers)?;
            if advise_safetensors && l + 1 < n_layers {
                oktin_core::cpu_engine::advise_layer_slice_willneed(loader, &layer_tensors[l + 1]);
            }
            cpu_layers.push(oktin_core::cpu_engine::CpuLayer::load_with_cache_timings(
                loader,
                l,
                use_q4,
                q4_cache.as_ref(),
                writer_guard
                    .as_mut()
                    .map(|w| w as &mut dyn oktin_loader::q4_cache::Q4CacheSink),
                Some(&mut *timings.borrow_mut()),
            )?);
            if let Some(bar) = cpu_progress.as_mut() {
                bar.set((l - gpu_layers + 1) as u64);
            }
        }
        if let Some(bar) = cpu_progress.as_mut() {
            bar.finish();
        }
    }

    let prf = meta.partial_rotary_factor;
    let rotary_dim = if prf > 0.0 && prf < 1.0 {
        (((head_dim as f32 * prf) as usize) & !1).clamp(2, head_dim)
    } else {
        head_dim
    };

    let cfg = ResidentConfig {
        hidden,
        q_dim,
        kv_dim,
        inter_dim,
        vocab,
        num_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        rms_eps,
        rope_theta,
        max_seq,
    };

    if let Some(writer) = cache_writer.into_inner() {
        let t_cw = std::time::Instant::now();
        if let Err(err) = writer.finish() {
            oktin_protocol::oktin_log!(
                oktin_protocol::LogLevel::Warn,
                "oktin-daemon",
                "q4_cache_write_failed",
                "async Q4 cache finalization failed (non-fatal, partial cache cleaned): {err}"
            );
        }
        timings.borrow_mut().cache_write += t_cw.elapsed();
    }
    if let Some(cache) = q4_cache {
        cache.evict_all();
        drop(cache);
    }

    let mut engine = ResidentCudaEngine::new_with_kv_quant(
        cfg.clone(),
        embed_w,
        final_norm_w,
        lm_head_w,
        layers,
        kv_quant,
    )
    .map_err(|e| format!("ResidentCudaEngine init failed: {e}"))?;
    if let Some((sh_w, sh_out)) = score_head {
        engine.set_score_head(sh_w, sh_out);
    }
    if !cpu_layers.is_empty() {
        let arch_desc =
            oktin_loader::arch::ModelArch::from_model_type(&meta.model_type).descriptor();
        let cpu_cfg = oktin_core::cpu_engine::CpuModelConfig {
            hidden: cfg.hidden,
            q_dim: cfg.q_dim,
            kv_dim: cfg.kv_dim,
            inter_dim: cfg.inter_dim,
            vocab: cfg.vocab,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            rotary_dim: cfg.rotary_dim,
            rms_eps: cfg.rms_eps,
            rope_theta: cfg.rope_theta,
            max_seq: cfg.max_seq,
            rmsnorm_unit_offset: arch_desc.rmsnorm_unit_offset,
            scale_embeddings: arch_desc.scale_embeddings,
            use_gelu_tanh: arch_desc.activation == oktin_loader::arch::ActivationKind::GeluTanh,
            query_pre_attn_scalar: meta.query_pre_attn_scalar,
            attn_logit_softcapping: meta.attn_logit_softcapping,
            final_logit_softcapping: meta.final_logit_softcapping,
            is_moe: arch_desc.is_moe,
            is_causal: meta.is_causal,
            is_encoder_post_ln: arch_desc.arch.is_encoder_only(),
            rope_scaling: oktin_core::cpu_engine::RopeScaling::None,
            hc_count: meta.hc_count,
            hc_lowrank: meta.hc_lowrank,
            norm_topk_prob: meta.norm_topk_prob,
            indexer_budget: meta.indexer_budget,
            indexer_compress_ratio: meta.indexer_compress_ratio,
            output_gate_sigmoid: meta.output_gate_type.as_deref() == Some("sigmoid"),
        };
        let rope =
            oktin_core::cpu_engine::Rope::new_partial(cfg.head_dim, cfg.rotary_dim, cfg.rope_theta);
        engine.set_cpu_overflow(Box::new(oktin_core::cpu_engine::CpuOverflowRunner {
            layers: cpu_layers,
            cfg: cpu_cfg,
            rope,
            scratch: oktin_core::cpu_engine::CpuDecodeScratch::default(),
        }));
    }
    engine
        .verify_kernels_loaded()
        .map_err(|e| format!("CUDA kernel self-check failed: {e}"))?;
    let _ = engine.warmup_graphs();
    oktin_protocol::oktin_log!(
        oktin_protocol::LogLevel::Info,
        "oktin-daemon",
        "cuda_load_timings",
        "{}",
        timings.into_inner().format_summary(t_load_start.elapsed())
    );
    Ok(engine)
}

#[cfg(feature = "qwen4-cuda")]
#[allow(clippy::too_many_arguments)]
fn load_qwen4_moe_resident(
    loader: &oktin_loader::ShardedSafeTensorsLoader,
    entries: &[oktin_loader::TensorEntry],
    meta: &oktin_loader::ModelMetadata,
    kv_quant: oktin_protocol::KvMode,
    max_seq: usize,
    n_layers: usize,
    num_full: usize,
    num_gdn: usize,
    full_head_dim: usize,
    gdn_k_heads: usize,
    gdn_v_heads: usize,
    gdn_k_dim: usize,
    gdn_v_dim: usize,
    gdn_conv_dim: usize,
    gdn_conv_kernel: usize,
    indexer_head_dim: usize,
    indexer_compress_ratio: usize,
    hc_count: usize,
    ple_conv_kernel: usize,
    ple_conv_dilation: usize,
    t_load_start: std::time::Instant,
) -> Result<ResidentCudaEngine, String> {
    use oktin_cuda::resident::{
        AttnBlockCuda, FfnBlockCuda, FullAttnKvPool, GdnStatePool, HyperConnCuda, PleConvStateCuda,
        PleCuda, QsaIndexerCuda, Qwen4HybridStateCuda, Qwen4MoeLayerCuda, Qwen4ScratchCuda,
    };

    let find_entry = |name: &str| -> Option<&oktin_loader::TensorEntry> {
        entries.iter().find(|e| e.name == name)
    };
    let read_bf16 = |name: &str| -> Result<(Vec<usize>, Vec<u8>), String> {
        let e = find_entry(name).ok_or_else(|| format!("missing qwen4 tensor: {name}"))?;
        let raw = loader
            .weights_slice(&e.name)
            .map_err(|err| format!("read {}: {err}", e.name))?;
        let bf16 = to_bf16_bytes(&e.name, e.dtype, raw)?;
        let out = bf16.into_owned();
        let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
        Ok((e.shape.clone(), out))
    };
    let read_f32_buf = |name: &str| -> Result<DeviceBuf, String> {
        let e = find_entry(name).ok_or_else(|| format!("missing qwen4 tensor: {name}"))?;
        let raw = loader
            .weights_slice(&e.name)
            .map_err(|err| format!("read {}: {err}", e.name))?;
        let f32_bytes: Vec<u8> = match e.dtype {
            TensorDtype::F32 => raw.to_vec(),
            TensorDtype::BF16 => {
                if !raw.len().is_multiple_of(2) {
                    return Err(format!("tensor '{name}' has odd BF16 byte length"));
                }
                let mut out = Vec::with_capacity(raw.len() * 2);
                for c in raw.as_chunks::<2>().0 {
                    let bits = (u16::from_le_bytes([c[0], c[1]]) as u32) << 16;
                    out.extend_from_slice(&bits.to_le_bytes());
                }
                out
            }
            TensorDtype::F16 => {
                if !raw.len().is_multiple_of(2) {
                    return Err(format!("tensor '{name}' has odd F16 byte length"));
                }
                let mut out = Vec::with_capacity(raw.len() * 2);
                for c in raw.as_chunks::<2>().0 {
                    let f = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    out.extend_from_slice(&f.to_le_bytes());
                }
                out
            }
            other => {
                return Err(format!(
                    "unsupported dtype {other:?} for f32 qwen4 tensor '{name}'"
                ));
            }
        };
        let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
        DeviceBuf::upload_bytes(&f32_bytes).map_err(|err| format!("upload {name}: {err}"))
    };
    let upload_bf16_weight = |name: &str| -> Result<DeviceWeight, String> {
        let (_shape, bf16) = read_bf16(name)?;
        DeviceWeight::upload_bf16(&bf16).map_err(|err| format!("upload {name}: {err}"))
    };
    let upload_q4_bf16scale = |name: &str| -> Result<(usize, usize, DeviceBuf, DeviceBuf), String> {
        let (shape, bf16) = read_bf16(name)?;
        if shape.len() != 2 {
            return Err(format!("expected 2D tensor for '{name}', got {:?}", shape));
        }
        let (out_dim, in_dim) = (shape[0], shape[1]);
        let (q4, scales) =
            oktin_quant::quant::quantize_bf16_3d_flattened_bf16scale(&bf16, 1, out_dim, in_dim)
                .ok_or_else(|| {
                    format!("failed to quantize 2D tensor '{name}' [{out_dim}, {in_dim}] to Q4_G64")
                })?;
        let d_q4 =
            DeviceBuf::upload_bytes(&q4).map_err(|err| format!("upload {name} q4: {err}"))?;
        let d_s =
            DeviceBuf::upload_bytes(&scales).map_err(|err| format!("upload {name} s: {err}"))?;
        Ok((out_dim, in_dim, d_q4, d_s))
    };
    let upload_q4_weight = |name: &str| -> Result<DeviceWeight, String> {
        let (shape, bf16) = read_bf16(name)?;
        if shape.len() == 2 && shape[1].is_multiple_of(64) {
            if let Some((q4, scales)) = oktin_quant::quant::quantize_bf16_3d_flattened_bf16scale(
                &bf16, 1, shape[0], shape[1],
            ) {
                return DeviceWeight::upload_q4_raw(&q4, &scales)
                    .map_err(|err| format!("upload {name} q4: {err}"));
            }
        }
        DeviceWeight::upload_bf16(&bf16).map_err(|err| format!("upload {name} bf16: {err}"))
    };
    let hidden = meta.hidden_size.max(1) as usize;
    let load_hc = |prefix: &str, require_inject: bool| -> Result<HyperConnCuda, String> {
        let hc_norm = read_f32_buf(&format!("{prefix}.hc_norm.weight"))?;
        let (lowrank, _in_d, mix_down_q4, mix_down_s) =
            upload_q4_bf16scale(&format!("{prefix}.input_mix_weight_down.weight"))?;
        let (_out_d, _lr, mix_up_q4, mix_up_s) =
            upload_q4_bf16scale(&format!("{prefix}.input_mix_weight_up.weight"))?;
        let inj_name = format!("{prefix}.block_inject_weight.weight");
        let (inject_q4, inject_s) = if require_inject || find_entry(&inj_name).is_some() {
            let (_io, _ii, q4, s) = upload_q4_bf16scale(&inj_name)?;
            (Some(q4), Some(s))
        } else {
            (None, None)
        };
        Ok(HyperConnCuda {
            hc_count,
            hidden,
            lowrank,
            hc_norm,
            mix_down_q4,
            mix_down_s,
            mix_up_q4,
            mix_up_s,
            inject_q4,
            inject_s,
        })
    };

    let embed_w = upload_bf16_weight("model.embed_tokens.weight")?;
    let lm_head_w = if find_entry("lm_head.weight").is_some() {
        Some(upload_bf16_weight("lm_head.weight")?)
    } else {
        None
    };
    let final_hc = load_hc("model.hyper_connection_mixer", false)?;
    // Placeholder 1D norm buffer for ResidentCudaEngine::new_with_kv_quant; Qwen4 forward uses final_hc.
    let final_norm_w = DeviceBuf::alloc(hidden * 4)
        .map_err(|err| format!("alloc final_norm placeholder: {err}"))?;

    let mut qwen4_layers = Vec::with_capacity(n_layers);
    let mut full_layer_to_slot = Vec::with_capacity(n_layers);
    let mut gdn_layer_to_slot = Vec::with_capacity(n_layers);
    let mut full_slots = 0usize;
    let mut gdn_slots = 0usize;
    let mut detected_num_experts = meta.num_experts.unwrap_or(0) as usize;
    let mut detected_moe_inter = meta.moe_intermediate_size.unwrap_or(0) as usize;
    let mut detected_shared_inter = 0usize;
    let mut detected_idx_heads = if meta.indexer_n_heads > 0 {
        meta.indexer_n_heads
    } else {
        4
    };
    let mut detected_idx_budget = meta.indexer_budget;
    let mut has_ple = false;

    for l in 0..n_layers {
        let base = format!("model.layers.{l}");
        let hc_pre_attn = load_hc(&format!("{base}.attn_hyper_connection"), true)?;
        let hc_pre_ffn = load_hc(&format!("{base}.mlp_hyper_connection"), true)?;

        let qkv_gdn_name = format!("{base}.linear_attn.in_proj_qkv.weight");
        let attn = if find_entry(&qkv_gdn_name).is_some() {
            gdn_layer_to_slot.push(Some(gdn_slots));
            full_layer_to_slot.push(None);
            gdn_slots += 1;
            let conv_b_name = format!("{base}.linear_attn.conv1d.bias");
            let conv_b = if find_entry(&conv_b_name).is_some() {
                Some(read_f32_buf(&conv_b_name)?)
            } else {
                None
            };
            AttnBlockCuda::LinearGdn {
                in_proj_qkv: upload_q4_weight(&qkv_gdn_name)?,
                in_proj_z: upload_q4_weight(&format!("{base}.linear_attn.in_proj_z.weight"))?,
                in_proj_a: upload_bf16_weight(&format!("{base}.linear_attn.in_proj_a.weight"))?,
                in_proj_b: upload_bf16_weight(&format!("{base}.linear_attn.in_proj_b.weight"))?,
                out_proj: upload_q4_weight(&format!("{base}.linear_attn.out_proj.weight"))?,
                conv_w: read_f32_buf(&format!("{base}.linear_attn.conv1d.weight"))?,
                conv_b,
                a_log: read_f32_buf(&format!("{base}.linear_attn.A_log"))?,
                dt_bias: read_f32_buf(&format!("{base}.linear_attn.dt_bias"))?,
                norm_w: read_f32_buf(&format!("{base}.linear_attn.norm.weight"))?,
                num_heads: gdn_v_heads,
                head_dim: gdn_v_dim.max(gdn_k_dim),
                conv_dim: gdn_conv_dim,
                conv_kernel_size: gdn_conv_kernel,
            }
        } else {
            full_layer_to_slot.push(Some(full_slots));
            gdn_layer_to_slot.push(None);
            full_slots += 1;
            let q_norm_name = format!("{base}.self_attn.q_norm.weight");
            let k_norm_name = format!("{base}.self_attn.k_norm.weight");
            let q_norm = if find_entry(&q_norm_name).is_some() {
                Some(read_f32_buf(&q_norm_name)?)
            } else {
                None
            };
            let k_norm = if find_entry(&k_norm_name).is_some() {
                Some(read_f32_buf(&k_norm_name)?)
            } else {
                None
            };
            let idx_proj_name = format!("{base}.self_attn.indexer.index_qk_proj.weight");
            let qsa_indexer = if find_entry(&idx_proj_name).is_some() {
                let q_ln = read_f32_buf(&format!("{base}.self_attn.indexer.q_layernorm.weight"))?;
                let k_ln = read_f32_buf(&format!("{base}.self_attn.indexer.k_layernorm.weight"))?;
                let n_h = if meta.indexer_n_heads > 0 {
                    meta.indexer_n_heads
                } else {
                    4
                };
                detected_idx_heads = n_h;
                detected_idx_budget = meta.indexer_budget;
                Some(QsaIndexerCuda {
                    n_heads: n_h,
                    head_dim: indexer_head_dim,
                    compress_ratio: indexer_compress_ratio,
                    budget_blocks: meta.indexer_budget,
                    index_qk_proj: upload_q4_weight(&idx_proj_name)?,
                    q_norm_w: q_ln,
                    k_norm_w: k_ln,
                })
            } else {
                None
            };
            AttnBlockCuda::FullAttn {
                q_w: upload_q4_weight(&format!("{base}.self_attn.q_proj.weight"))?,
                k_w: upload_q4_weight(&format!("{base}.self_attn.k_proj.weight"))?,
                v_w: upload_q4_weight(&format!("{base}.self_attn.v_proj.weight"))?,
                o_w: upload_q4_weight(&format!("{base}.self_attn.o_proj.weight"))?,
                q_norm,
                k_norm,
                qsa_indexer,
            }
        };

        let fused_gu_name = format!("{base}.mlp.experts.gate_up_proj");
        let ffn = if find_entry(&fused_gu_name).is_some() {
            let (gu_shape, gu_bf16) = read_bf16(&fused_gu_name)?;
            if gu_shape.len() != 3 || !gu_shape[1].is_multiple_of(2) {
                return Err(format!(
                    "layer {l}: invalid 3D experts.gate_up_proj shape {:?}",
                    gu_shape
                ));
            }
            let num_experts = gu_shape[0];
            let two_inter = gu_shape[1];
            let inter_dim = two_inter / 2;
            let in_dim = gu_shape[2];
            detected_num_experts = detected_num_experts.max(num_experts);
            detected_moe_inter = detected_moe_inter.max(inter_dim);
            let (gu_q4, gu_s) = oktin_quant::quant::quantize_bf16_3d_flattened_bf16scale(
                &gu_bf16,
                num_experts,
                two_inter,
                in_dim,
            )
            .ok_or_else(|| format!("layer {l}: failed to quantize 3D gate_up_proj"))?;
            let (down_shape, down_bf16) = read_bf16(&format!("{base}.mlp.experts.down_proj"))?;
            if down_shape.len() != 3 {
                return Err(format!(
                    "layer {l}: invalid 3D experts.down_proj shape {:?}",
                    down_shape
                ));
            }
            let (down_q4, down_s) = oktin_quant::quant::quantize_bf16_3d_flattened_bf16scale(
                &down_bf16,
                down_shape[0],
                down_shape[1],
                down_shape[2],
            )
            .ok_or_else(|| format!("layer {l}: failed to quantize 3D down_proj"))?;

            let (_, router_bf16) = read_bf16(&format!("{base}.mlp.gate.weight"))?;
            let shared_gate_name = format!("{base}.mlp.shared_expert.gate_proj.weight");
            let shared_inter_dim = find_entry(&shared_gate_name)
                .and_then(|e| e.shape.first().copied())
                .unwrap_or(inter_dim);
            detected_shared_inter = detected_shared_inter.max(shared_inter_dim);

            FfnBlockCuda::Moe {
                router_gate_bf16: DeviceBuf::upload_bytes(&router_bf16)
                    .map_err(|err| format!("layer {l}: upload router_gate: {err}"))?,
                gate_up_q4: DeviceBuf::upload_bytes(&gu_q4)
                    .map_err(|err| format!("layer {l}: upload gate_up_q4: {err}"))?,
                gate_up_s: DeviceBuf::upload_bytes(&gu_s)
                    .map_err(|err| format!("layer {l}: upload gate_up_s: {err}"))?,
                down_q4: DeviceBuf::upload_bytes(&down_q4)
                    .map_err(|err| format!("layer {l}: upload down_q4: {err}"))?,
                down_s: DeviceBuf::upload_bytes(&down_s)
                    .map_err(|err| format!("layer {l}: upload down_s: {err}"))?,
                shared_gate_w: upload_q4_weight(&shared_gate_name)?,
                shared_up_w: upload_q4_weight(&format!("{base}.mlp.shared_expert.up_proj.weight"))?,
                shared_down_w: upload_q4_weight(&format!(
                    "{base}.mlp.shared_expert.down_proj.weight"
                ))?,
                shared_gate_scaler: upload_bf16_weight(&format!(
                    "{base}.mlp.shared_expert_gate.weight"
                ))?,
                num_experts,
                inter_dim,
                shared_inter_dim,
                norm_topk_prob: meta.norm_topk_prob,
            }
        } else {
            FfnBlockCuda::Dense {
                gate_w: upload_q4_weight(&format!("{base}.mlp.gate_proj.weight"))?,
                up_w: upload_q4_weight(&format!("{base}.mlp.up_proj.weight"))?,
                down_w: upload_q4_weight(&format!("{base}.mlp.down_proj.weight"))?,
            }
        };

        let ple_key_name = format!("{base}.ple.key_proj.weight");
        let ple = if find_entry(&ple_key_name).is_some() {
            has_ple = true;
            let (_ko, _ki, key_proj_q4, key_proj_s) = upload_q4_bf16scale(&ple_key_name)?;
            let (_vo, _vi, val_proj_q4, val_proj_s) =
                upload_q4_bf16scale(&format!("{base}.ple.value_proj.weight"))?;
            Some(PleCuda {
                hc_count,
                hidden,
                kernel_size: ple_conv_kernel,
                dilation: ple_conv_dilation,
                key_proj_q4,
                key_proj_s,
                val_proj_q4,
                val_proj_s,
                norm_key: read_f32_buf(&format!("{base}.ple.norm_key.weight"))?,
                norm_query: read_f32_buf(&format!("{base}.ple.norm_query.weight"))?,
                norm_conv: read_f32_buf(&format!("{base}.ple.norm_conv.weight"))?,
                conv_w: read_f32_buf(&format!("{base}.ple.conv1d.weight"))?,
            })
        } else {
            None
        };

        qwen4_layers.push(Qwen4MoeLayerCuda {
            layer_idx: l,
            hc_pre_attn,
            attn,
            hc_pre_ffn,
            ffn,
            ple,
        });
    }

    let num_kv_heads = meta.num_key_value_heads.max(1) as usize;
    let kv_dim = num_kv_heads * full_head_dim;
    let num_heads = meta.num_attention_heads.max(1) as usize;
    let q_dim = num_heads * full_head_dim;
    let max_batch = 64usize;
    let rope_theta = if meta.rope_theta > 0.0 {
        meta.rope_theta
    } else {
        10_000_000.0
    };
    let rms_eps = if meta.rms_norm_eps > 0.0 {
        meta.rms_norm_eps
    } else {
        1e-6
    };

    let full_attn_pool = FullAttnKvPool::alloc(
        full_layer_to_slot,
        max_seq,
        kv_dim,
        num_kv_heads,
        kv_quant,
        indexer_head_dim,
        indexer_compress_ratio,
        detected_idx_budget,
        max_batch,
    )
    .map_err(|err| format!("alloc FullAttnKvPool: {err}"))?;
    let gdn_pool = GdnStatePool::alloc(
        gdn_layer_to_slot,
        gdn_v_heads,
        gdn_k_dim,
        gdn_v_dim,
        gdn_conv_dim,
        gdn_conv_kernel,
    )
    .map_err(|err| format!("alloc GdnStatePool: {err}"))?;
    let ple_state = if has_ple {
        Some(
            PleConvStateCuda::alloc(
                hc_count,
                hidden,
                ple_conv_kernel,
                ple_conv_dilation,
                0,
                oktin_cuda::resident::PLE_H2D_STAGING_MAX_BYTES,
            )
            .map_err(|err| format!("alloc PleConvStateCuda: {err}"))?,
        )
    } else {
        None
    };
    let scratch = Qwen4ScratchCuda::alloc(
        max_batch,
        max_seq,
        hc_count,
        hidden,
        detected_num_experts.max(1),
        detected_moe_inter.max(1),
        detected_shared_inter.max(1),
        detected_idx_heads.max(1),
        indexer_head_dim.max(1),
        rope_theta,
    )
    .map_err(|err| format!("alloc Qwen4ScratchCuda: {err}"))?;
    let qwen4_state = Qwen4HybridStateCuda {
        full_attn_pool,
        gdn_pool,
        ple_state,
        scratch,
    };

    let cfg = ResidentConfig {
        hidden,
        q_dim,
        kv_dim,
        inter_dim: detected_moe_inter
            .max(meta.intermediate_size as usize)
            .max(1),
        vocab: meta.vocab_size.max(1) as usize,
        num_heads,
        num_kv_heads,
        head_dim: full_head_dim,
        rotary_dim: meta.rotary_dim.unwrap_or(full_head_dim as u32) as usize,
        rms_eps,
        rope_theta,
        max_seq,
    };

    let mut engine = ResidentCudaEngine::new_with_kv_quant(
        cfg,
        embed_w,
        final_norm_w,
        lm_head_w,
        Vec::new(),
        kv_quant,
    )
    .map_err(|err| format!("init ResidentCudaEngine for qwen4: {err}"))?;
    engine.attach_qwen4_moe(qwen4_layers, final_hc, qwen4_state);

    oktin_protocol::oktin_log!(
        oktin_protocol::LogLevel::Info,
        "oktin-daemon",
        "qwen4_cuda_loaded",
        "layers={n_layers} (full={num_full}, gdn={num_gdn}, ple={has_ple}) experts={detected_num_experts} elapsed_ms={}",
        t_load_start.elapsed().as_millis()
    );
    Ok(engine)
}
