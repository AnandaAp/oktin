use super::*;
use crate::arch::ModelArch;
use std::collections::BTreeMap;

fn string_array_in(obj: &BTreeMap<String, JsonValue>, key: &str) -> Vec<String> {
    obj.get(key)
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn is_non_text_tower_name(name: &str) -> bool {
    name == "model.visual"
        || name == "visual"
        || name.starts_with("model.visual.")
        || name.starts_with("visual.")
        || name.starts_with("vision_tower.")
        || name.starts_with("model.vision_tower.")
        || name.starts_with("vision_model.")
        || name.starts_with("model.vision_model.")
        || name.starts_with("mtp.")
        || name.starts_with("model.mtp.")
}

/// Canonicalizes Hugging Face checkpoint keys to Oktin's text-decoder naming
/// (`model.language_model.layers.N.*` -> `model.layers.N.*`, `model.language_model.norm.weight`
/// -> `model.norm.weight`). Returns `None` for non-text towers that text-only inference ignores
/// (`model.visual.*`, `vision_tower.*`, `vision_model.*`, `mtp.*`, `model.mtp.*`).
fn canonical_text_tensor_name(name: &str) -> Option<String> {
    if is_non_text_tower_name(name) {
        return None;
    }
    for prefix in ["model.language_model.", "language_model."] {
        if let Some(rest) = name.strip_prefix(prefix) {
            if is_non_text_tower_name(rest) {
                return None;
            }
            if rest == "lm_head.weight" {
                return Some("lm_head.weight".to_string());
            }
            return Some(format!("model.{rest}"));
        }
    }
    Some(name.to_string())
}

/// Parses GDN / hybrid linear-attention dimensions from a Qwen3.5-family `config.json`.
///
/// Returns `Ok(None)` for non-hybrid models (e.g. Qwen2/Llama/Mamba configs), and fails fast
/// when a hybrid config declares `layer_types` but omits required GDN dimensions or has
/// inconsistent layer counts.
fn parse_linear_attention_config(
    cfg: &BTreeMap<String, JsonValue>,
    text_cfg: Option<&BTreeMap<String, JsonValue>>,
    layer_types: &[String],
    num_hidden_layers: usize,
    model_type: &str,
) -> Result<Option<LinearAttentionConfig>, LoaderError> {
    const GDN_KEYS: [&str; 6] = [
        "linear_conv_kernel_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_attn_config",
    ];
    let is_qwen35 = matches!(
        ModelArch::from_model_type(model_type),
        ModelArch::Qwen3_5 | ModelArch::Qwen4Moe
    );
    let has_any_gdn_key = GDN_KEYS
        .iter()
        .any(|k| text_cfg.is_some_and(|t| t.contains_key(*k)) || cfg.contains_key(*k));
    let has_linear_layers = layer_types
        .iter()
        .any(|t| t.eq_ignore_ascii_case("linear_attention"));
    if !is_qwen35 && !has_any_gdn_key && !has_linear_layers {
        return Ok(None);
    }

    if layer_types.is_empty() {
        if is_qwen35 {
            return Err(LoaderError::InvalidFormat(format!(
                "{model_type} config missing layer_types (expected linear_attention / full_attention entries)"
            )));
        }
    } else {
        if let Some(bad) = layer_types.iter().find(|t| {
            !t.eq_ignore_ascii_case("linear_attention") && !t.eq_ignore_ascii_case("full_attention")
        }) {
            return Err(LoaderError::InvalidFormat(format!(
                "unsupported layer type '{bad}' in layer_types (expected linear_attention or full_attention)"
            )));
        }
        if num_hidden_layers > 0 && layer_types.len() != num_hidden_layers {
            return Err(LoaderError::InvalidFormat(format!(
                "layer_types has {} entries but num_hidden_layers={num_hidden_layers}",
                layer_types.len()
            )));
        }
    }

    if !has_linear_layers && !has_any_gdn_key {
        return Ok(None);
    }

    let nested = text_cfg
        .and_then(|t| t.get("linear_attn_config"))
        .or_else(|| cfg.get("linear_attn_config"))
        .and_then(JsonValue::as_object);
    let num = |key: &str| -> Option<usize> {
        text_cfg
            .and_then(|t| t.get(key))
            .or_else(|| cfg.get(key))
            .or_else(|| nested.and_then(|n| n.get(key)))
            .and_then(JsonValue::as_u64)
            .map(|v| v as usize)
    };
    let flag = |key: &str| -> bool {
        text_cfg
            .and_then(|t| t.get(key))
            .or_else(|| cfg.get(key))
            .and_then(JsonValue::as_bool)
            .unwrap_or(false)
    };

    let mut missing: Vec<&str> = Vec::new();
    let conv_kernel_dim = num("linear_conv_kernel_dim").unwrap_or_else(|| {
        missing.push("linear_conv_kernel_dim");
        0
    });
    let num_key_heads = num("linear_num_key_heads").unwrap_or_else(|| {
        missing.push("linear_num_key_heads");
        0
    });
    let num_value_heads = num("linear_num_value_heads").unwrap_or_else(|| {
        missing.push("linear_num_value_heads");
        0
    });
    let key_head_dim = num("linear_key_head_dim").unwrap_or_else(|| {
        missing.push("linear_key_head_dim");
        0
    });
    let value_head_dim = num("linear_value_head_dim").unwrap_or_else(|| {
        missing.push("linear_value_head_dim");
        0
    });
    if !missing.is_empty() {
        return Err(LoaderError::InvalidFormat(format!(
            "hybrid linear-attention config missing required params: {}",
            missing.join(", ")
        )));
    }
    if [
        conv_kernel_dim,
        num_key_heads,
        num_value_heads,
        key_head_dim,
        value_head_dim,
    ]
    .contains(&0)
    {
        return Err(LoaderError::InvalidFormat(
            "hybrid linear-attention params must be non-zero (conv kernel, head counts, head dims)"
                .to_string(),
        ));
    }
    let full_attention_interval = num("full_attention_interval").unwrap_or_else(|| {
        layer_types
            .iter()
            .position(|t| t.eq_ignore_ascii_case("full_attention"))
            .map(|i| i + 1)
            .unwrap_or(0)
    });
    Ok(Some(LinearAttentionConfig {
        conv_kernel_dim,
        num_key_heads,
        num_value_heads,
        key_head_dim,
        value_head_dim,
        full_attention_interval,
        attn_output_gate: flag("attn_output_gate"),
    }))
}

struct DetectedCapabilities {
    capabilities: Vec<String>,
    is_causal: bool,
    is_linear: bool,
    has_vision: bool,
    has_audio: bool,
    architectures: Vec<String>,
    layer_types: Vec<String>,
}

/// Inspects `config.json` and detects capabilities across causal LMs, encoders
/// (embeddings/rerankers/classifiers), hybrid linear-attention models (`Qwen3.5`/Mamba),
/// vision-language models, and audio/ASR models. Only truly unknown `model_type` values
/// fail fast here so multi-modal checkpoints can always be inspected cleanly.
fn detect_config_capabilities(cfg: &JsonValue) -> Result<DetectedCapabilities, LoaderError> {
    let Some(root) = cfg.as_object() else {
        return Ok(DetectedCapabilities {
            capabilities: Vec::new(),
            is_causal: true,
            is_linear: false,
            has_vision: false,
            has_audio: false,
            architectures: Vec::new(),
            layer_types: Vec::new(),
        });
    };
    let text_cfg = root.get("text_config").and_then(JsonValue::as_object);

    let model_type = root
        .get("model_type")
        .and_then(JsonValue::as_str)
        .or_else(|| {
            text_cfg
                .and_then(|t| t.get("model_type"))
                .and_then(JsonValue::as_str)
        })
        .map(str::to_string);

    let mut architectures = string_array_in(root, "architectures");
    let mut layer_types = string_array_in(root, "layer_types");
    if let Some(t) = text_cfg {
        architectures.extend(string_array_in(t, "architectures"));
        layer_types.extend(string_array_in(t, "layer_types"));
    }

    let has_vision = root
        .get("vision_config")
        .is_some_and(|v| !matches!(v, JsonValue::Null))
        || text_cfg.is_some_and(|t| {
            t.get("vision_config")
                .is_some_and(|v| !matches!(v, JsonValue::Null))
        })
        || architectures.iter().any(|a| {
            let l = a.to_ascii_lowercase();
            l.contains("forimagetotext") || l.contains("forvision") || l.contains("_vl")
        });
    let has_audio = root
        .get("audio_config")
        .is_some_and(|v| !matches!(v, JsonValue::Null))
        || model_type
            .as_deref()
            .is_some_and(|mt| mt.eq_ignore_ascii_case("whisper"))
        || architectures.iter().any(|a| {
            let l = a.to_ascii_lowercase();
            l.contains("whisper") || l.contains("audio")
        });
    let has_linear_attn = root
        .get("linear_attn_config")
        .is_some_and(|v| !matches!(v, JsonValue::Null))
        || text_cfg.is_some_and(|t| {
            t.get("linear_attn_config")
                .is_some_and(|v| !matches!(v, JsonValue::Null))
        })
        || layer_types
            .iter()
            .any(|t| t.eq_ignore_ascii_case("linear_attention"));

    let arch = model_type
        .as_deref()
        .map(ModelArch::from_model_type)
        .unwrap_or(ModelArch::Unknown);
    if let Some(mt) = model_type.as_deref()
        && !arch.is_supported()
    {
        let reason = format!(
            "unsupported model_type '{mt}'; supported types: {}",
            ModelArch::supported_model_types().join(", ")
        );
        return Err(LoaderError::UnsupportedArchitecture {
            model_type,
            architectures,
            reason,
        });
    }

    let desc = arch.descriptor();
    let is_causal = desc.is_causal;
    let is_linear = has_linear_attn || desc.has_linear_attention;
    let mut caps = Vec::new();
    let is_seq_cls = architectures
        .iter()
        .any(|a| a.to_ascii_lowercase().contains("forsequenceclassification"));
    let is_reward = architectures
        .iter()
        .any(|a| a.to_ascii_lowercase().contains("forreward"));

    if is_seq_cls || is_reward {
        caps.push("classification".to_string());
        caps.push("rerank".to_string());
    }
    if arch.is_encoder_only() {
        caps.push("embedding".to_string());
        if !caps.iter().any(|c| c == "rerank") {
            caps.push("rerank".to_string());
        }
    } else if !matches!(arch, ModelArch::Whisper) && !is_seq_cls && !is_reward {
        caps.push("text-generation".to_string());
        if desc.supports_embedding {
            caps.push("embedding".to_string());
        }
    }
    if is_linear {
        caps.push("hybrid-linear".to_string());
    }
    if has_vision {
        caps.push("vision-language".to_string());
    }
    if has_audio {
        caps.push("audio-asr".to_string());
    }
    Ok(DetectedCapabilities {
        capabilities: caps,
        is_causal,
        is_linear,
        has_vision,
        has_audio,
        architectures,
        layer_types,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleShardEntry {
    pub shard_idx: usize,
    pub byte_offset: usize,
    pub byte_len: usize,
    pub rows: usize,
    pub dim: usize,
}

/// Matches canonical `model.layers.<layer>.ple.ple_embedding.ngram_embedding.shard_<part>.weight`.
fn parse_ple_shard_key(canonical_name: &str) -> Option<(usize, usize)> {
    let rest = canonical_name.strip_prefix("model.layers.")?;
    let (layer_str, tail) = rest.split_once(".ple.ple_embedding.ngram_embedding.shard_")?;
    let part_str = tail.strip_suffix(".weight")?;
    let layer_idx = layer_str.parse::<usize>().ok()?;
    let part_idx = part_str.parse::<usize>().ok()?;
    Some((layer_idx, part_idx))
}

/// Owned, zero-copy host-mmap store for Per-Layer N-gram Embedding (PLE) BF16 shards.
///
/// Retains only the `WeightMap` shards referenced by PLE tables so non-PLE model shards can
/// be unmapped after resident loading completes.
#[derive(Clone, Debug)]
pub struct PleShardStore {
    shards: Vec<std::sync::Arc<WeightMap>>,
    ple_shards: HashMap<usize, Vec<PleShardEntry>>,
}

impl PleShardStore {
    /// Returns true if this store has validated PLE shards for `layer_idx` (0-indexed).
    pub fn has_layer(&self, layer_idx: usize) -> bool {
        self.ple_shards
            .get(&layer_idx)
            .is_some_and(|parts| !parts.is_empty())
    }

    /// Returns the per-row embedding width (`dim`) of the PLE table for `layer_idx`.
    pub fn layer_dim(&self, layer_idx: usize) -> Option<usize> {
        self.ple_shards
            .get(&layer_idx)
            .and_then(|parts| parts.first())
            .map(|e| e.dim)
    }

    /// Zero-copy lookup of a single BF16 PLE row (`dim * 2` bytes) directly from the host mmap.
    pub fn row_bf16(&self, layer_idx: usize, global_row: usize) -> Option<&[u8]> {
        let parts = self.ple_shards.get(&layer_idx)?;
        let first_rows = parts.first()?.rows;
        if first_rows == 0 {
            return None;
        }
        let part_idx = global_row / first_rows;
        let local_row = global_row % first_rows;
        let entry = parts.get(part_idx)?;
        if local_row >= entry.rows {
            return None;
        }
        let row_bytes = entry.dim.checked_mul(2)?;
        let row_rel = local_row.checked_mul(row_bytes)?;
        let row_end = row_rel.checked_add(row_bytes)?;
        if row_end > entry.byte_len {
            return None;
        }
        let abs_offset = entry.byte_offset.checked_add(row_rel)?;
        self.shards
            .get(entry.shard_idx)?
            .raw_slice(abs_offset, row_bytes)
    }
}

#[derive(Debug)]
pub struct SafeTensorsLoader {
    shards: Vec<std::sync::Arc<WeightMap>>,
    metadata: ModelMetadata,
    entries: Vec<TensorEntry>,
    /// Maps tensor name -> (shard_idx, entry_idx)
    entry_index: HashMap<String, (usize, usize)>,
    /// Maps 0-indexed layer_idx -> part-ordered PLE shard descriptors (host-mmap only).
    ple_shards: HashMap<usize, Vec<PleShardEntry>>,
}

impl SafeTensorsLoader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, LoaderError> {
        Self::open_impl(path.as_ref(), None)
    }

    /// Only for the multimodal runner that handles the visual tower and M-RoPE.
    pub fn open_qwen3_vl(path: &Path) -> Result<Self, LoaderError> {
        Self::open_impl(path, Some("qwen3_vl"))
    }

    /// Keep the visual tower without discarding the hybrid decoder metadata.
    pub fn open_qwen3_5_vl(path: &Path) -> Result<Self, LoaderError> {
        Self::open_impl(path, Some("qwen3_5"))
    }

    fn open_impl(path: &Path, vl: Option<&str>) -> Result<Self, LoaderError> {
        let format = detect_format(path);
        match format {
            ModelFormat::SafeTensors => Self::open_shards(&[path.to_path_buf()], format, vl),
            ModelFormat::SafeTensorsSharded => {
                let text = fs::read_to_string(path)?;
                let root = parse_json(&text).map_err(LoaderError::InvalidFormat)?;
                let weight_map = root
                    .as_object()
                    .and_then(|o| o.get("weight_map"))
                    .and_then(JsonValue::as_object)
                    .ok_or_else(|| {
                        LoaderError::InvalidFormat("index.json missing weight_map".to_string())
                    })?;

                let parent = path.parent().unwrap_or_else(|| Path::new("."));
                let mut shard_paths = Vec::new();
                for val in weight_map.values() {
                    if let Some(fname) = val.as_str() {
                        let mut comps = Path::new(fname).components();
                        let valid_single_file = matches!(
                            (comps.next(), comps.next()),
                            (Some(std::path::Component::Normal(_)), None)
                        );
                        if !valid_single_file {
                            return Err(LoaderError::InvalidFormat(format!(
                                "invalid shard filename in weight_map (path traversal blocked): {fname}"
                            )));
                        }
                        let p = parent.join(fname);
                        if !shard_paths.contains(&p) {
                            shard_paths.push(p);
                        }
                    }
                }
                if shard_paths.is_empty() {
                    return Err(LoaderError::InvalidFormat(
                        "no shard files found in weight_map".to_string(),
                    ));
                }
                Self::open_shards(&shard_paths, format, vl)
            }
            _ => Err(LoaderError::InvalidFormat(format!(
                "unsupported safetensors path: {}",
                path.display()
            ))),
        }
    }

    fn open_shards(
        shard_paths: &[PathBuf],
        format: ModelFormat,
        vl: Option<&str>,
    ) -> Result<Self, LoaderError> {
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut entries = Vec::new();
        let mut entry_index = HashMap::new();
        let mut ple_parts_by_layer: HashMap<usize, Vec<(usize, PleShardEntry)>> = HashMap::new();
        let mut has_fused_3d_experts = false;

        for (shard_idx, sp) in shard_paths.iter().enumerate() {
            let file = File::open(sp)?;
            let mmap = unsafe { MmapOptions::new().map(&file)? };
            if mmap.len() < 8 {
                return Err(LoaderError::FileTooShort {
                    actual: mmap.len(),
                    expected_min: 8,
                });
            }
            const MAX_SAFETENSORS_HEADER_BYTES: usize = 100 * 1024 * 1024;
            let header_len_u64 = u64::from_le_bytes([
                mmap[0], mmap[1], mmap[2], mmap[3], mmap[4], mmap[5], mmap[6], mmap[7],
            ]);
            let header_len = usize::try_from(header_len_u64)
                .map_err(|_| LoaderError::InvalidFormat("header_len overflow".to_string()))?;
            if header_len > MAX_SAFETENSORS_HEADER_BYTES {
                return Err(LoaderError::InvalidFormat(
                    "safetensors header_len exceeds 100 MiB safety cap".to_string(),
                ));
            }
            let data_base = 8usize
                .checked_add(header_len)
                .ok_or_else(|| LoaderError::InvalidFormat("header_len overflow".to_string()))?;
            if data_base > mmap.len() {
                return Err(LoaderError::InvalidFormat(
                    "safetensors header_len exceeds file length".to_string(),
                ));
            }

            let header_str = std::str::from_utf8(&mmap[8..data_base]).map_err(|e| {
                LoaderError::InvalidFormat(format!("invalid safetensors UTF-8 header: {e}"))
            })?;
            let root = parse_json(header_str).map_err(LoaderError::InvalidFormat)?;
            let obj = root.as_object().ok_or_else(|| {
                LoaderError::InvalidFormat("safetensors header is not a JSON object".to_string())
            })?;

            let mut shard_has_ple = false;
            for (name, val) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let Some(canonical_name) = canonical_text_tensor_name(name).or_else(|| {
                    (vl.is_some() && name.starts_with("model.visual.")).then(|| name.clone())
                }) else {
                    // Vision tower / MTP draft tensors are outside text-only inference scope.
                    continue;
                };
                let t_obj = val.as_object().ok_or_else(|| {
                    LoaderError::InvalidFormat(format!("tensor '{name}' is not an object"))
                })?;

                let dtype_str = t_obj
                    .get("dtype")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| LoaderError::InvalidFormat(format!("'{name}' missing dtype")))?;
                let dtype = TensorDtype::from_safetensors_str(dtype_str).ok_or_else(|| {
                    LoaderError::InvalidFormat(format!(
                        "unsupported dtype '{dtype_str}' in '{name}'"
                    ))
                })?;

                let shape_arr = t_obj
                    .get("shape")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| LoaderError::InvalidFormat(format!("'{name}' missing shape")))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                for dim_val in shape_arr {
                    shape.push(dim_val.as_u64().ok_or_else(|| {
                        LoaderError::InvalidFormat(format!("invalid shape dim in '{name}'"))
                    })? as usize);
                }

                if shape.is_empty() {
                    return Err(LoaderError::InvalidFormat(format!(
                        "tensor '{name}' has empty shape (ndim=0)"
                    )));
                }
                let offsets = t_obj
                    .get("data_offsets")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| {
                        LoaderError::InvalidFormat(format!("'{name}' missing data_offsets"))
                    })?;
                if offsets.len() != 2 {
                    return Err(LoaderError::InvalidFormat(format!(
                        "'{name}' data_offsets must have 2 elements"
                    )));
                }
                let rel_start = offsets[0].as_u64().ok_or_else(|| {
                    LoaderError::InvalidFormat(format!("invalid start offset in '{name}'"))
                })? as usize;
                let rel_end = offsets[1].as_u64().ok_or_else(|| {
                    LoaderError::InvalidFormat(format!("invalid end offset in '{name}'"))
                })? as usize;
                let abs_end = data_base.checked_add(rel_end).ok_or_else(|| {
                    LoaderError::InvalidFormat(format!("'{name}' data_offsets overflow"))
                })?;
                if rel_end < rel_start || abs_end > mmap.len() {
                    return Err(LoaderError::OutOfBounds {
                        offset: rel_start,
                        len: rel_end.saturating_sub(rel_start),
                        available: mmap.len().saturating_sub(data_base),
                    });
                }

                let byte_len = rel_end - rel_start;
                let elem_count = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| {
                        LoaderError::InvalidFormat(format!("'{name}' shape element count overflow"))
                    })?;
                if dtype.element_size() > 0 {
                    let expected_bytes =
                        elem_count
                            .checked_mul(dtype.element_size())
                            .ok_or_else(|| {
                                LoaderError::InvalidFormat(format!(
                                    "'{name}' expected byte length overflow"
                                ))
                            })?;
                    if byte_len != expected_bytes {
                        return Err(LoaderError::InvalidFormat(format!(
                            "'{name}' byte length mismatch: got {byte_len}, expected {expected_bytes}"
                        )));
                    }
                }
                if entry_index.contains_key(name.as_str()) {
                    return Err(LoaderError::InvalidFormat(format!(
                        "duplicate tensor name '{name}' across shards"
                    )));
                }

                if canonical_name.ends_with(".mlp.experts.gate_up_proj") && shape.len() == 3 {
                    has_fused_3d_experts = true;
                }
                if let Some((ple_layer, ple_part)) = parse_ple_shard_key(&canonical_name) {
                    if dtype != TensorDtype::BF16 || shape.len() != 2 {
                        return Err(LoaderError::InvalidFormat(format!(
                            "PLE shard '{canonical_name}' must be 2D BF16, got {dtype:?} with shape {shape:?}"
                        )));
                    }
                    shard_has_ple = true;
                    ple_parts_by_layer.entry(ple_layer).or_default().push((
                        ple_part,
                        PleShardEntry {
                            shard_idx,
                            byte_offset: data_base + rel_start,
                            byte_len,
                            rows: shape[0],
                            dim: shape[1],
                        },
                    ));
                }

                let entry_idx = entries.len();
                entries.push(TensorEntry {
                    name: canonical_name.clone(),
                    dtype,
                    shape,
                    data_offset: (data_base + rel_start) as u64,
                    byte_len,
                    quant_meta: None,
                });
                if entry_index
                    .insert(canonical_name.clone(), (shard_idx, entry_idx))
                    .is_some()
                {
                    return Err(LoaderError::InvalidFormat(format!(
                        "duplicate tensor name after text-decoder mapping: {canonical_name}"
                    )));
                }
            }

            let wm = WeightMap::new(mmap, file);
            if shard_has_ple && let Err(err) = wm.advise_random() {
                eprintln!(
                    "oktin-loader: madvise(MADV_RANDOM) failed for PLE shard {shard_idx}: {err}"
                );
            }
            shards.push(std::sync::Arc::new(wm));
        }

        let mut metadata = ModelMetadata {
            format,
            tensor_count: entries.len() as u32,
            ..ModelMetadata::default()
        };

        if let Some(first_shard) = shard_paths.first()
            && let Some(parent) = first_shard.parent()
        {
            let config_path = parent.join("config.json");
            if config_path.exists() {
                let cfg_text = fs::read_to_string(&config_path).map_err(LoaderError::Io)?;
                let mut cfg_val = parse_json(&cfg_text).map_err(LoaderError::InvalidFormat)?;
                if let Some(expected) = vl
                    && let JsonValue::Object(cfg) = &mut cfg_val
                {
                    if cfg.get("model_type").and_then(JsonValue::as_str) != Some(expected) {
                        return Err(LoaderError::InvalidFormat(format!("expected {expected}")));
                    }
                    // The language tower uses Qwen3 weights. Position indices are supplied by the runner.
                    if expected == "qwen3_vl" {
                        cfg.insert("model_type".into(), JsonValue::String("qwen3".into()));
                    }
                }
                let detected = detect_config_capabilities(&cfg_val)?;
                if let JsonValue::Object(cfg) = cfg_val {
                    let text_cfg = cfg.get("text_config").and_then(JsonValue::as_object);
                    // Matches existing multimodal loader convention: check root config first,
                    // then fall back to nested `text_config` (where Qwen4 text fields reside).
                    let get_val =
                        |key: &str| cfg.get(key).or_else(|| text_cfg.and_then(|t| t.get(key)));
                    let rope_params = text_cfg
                        .and_then(|t| t.get("rope_parameters"))
                        .and_then(JsonValue::as_object)
                        .or_else(|| cfg.get("rope_parameters").and_then(JsonValue::as_object));
                    metadata.capabilities = detected.capabilities;
                    metadata.is_causal = detected.is_causal;
                    metadata.has_linear_attention = detected.is_linear;
                    metadata.has_vision = detected.has_vision;
                    metadata.has_audio = detected.has_audio;
                    metadata.architectures = detected.architectures;
                    metadata.layer_types = detected.layer_types;
                    metadata.num_labels = get_val("num_labels")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as usize);

                    metadata.model_type = cfg
                        .get("model_type")
                        .and_then(JsonValue::as_str)
                        .or_else(|| {
                            text_cfg
                                .and_then(|t| t.get("model_type"))
                                .and_then(JsonValue::as_str)
                        })
                        .unwrap_or("")
                        .to_string();
                    metadata.hidden_size = get_val("hidden_size")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.layer_count = get_val("num_hidden_layers")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.vocab_size = get_val("vocab_size")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.num_attention_heads = get_val("num_attention_heads")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.num_key_value_heads = get_val("num_key_value_heads")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.intermediate_size = get_val("intermediate_size")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.head_dim = get_val("head_dim")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as usize);
                    metadata.hidden_act = get_val("hidden_act")
                        .or_else(|| get_val("hidden_activation"))
                        .and_then(JsonValue::as_str)
                        .map(str::to_string);
                    metadata.tie_word_embeddings = get_val("tie_word_embeddings")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false);
                    metadata.query_pre_attn_scalar = get_val("query_pre_attn_scalar")
                        .and_then(JsonValue::as_f64)
                        .map(|v| v as f32);
                    metadata.attn_logit_softcapping = get_val("attn_logit_softcapping")
                        .and_then(JsonValue::as_f64)
                        .map(|v| v as f32);
                    metadata.final_logit_softcapping = get_val("final_logit_softcapping")
                        .and_then(JsonValue::as_f64)
                        .map(|v| v as f32);
                    metadata.sliding_window = get_val("sliding_window")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as usize);
                    metadata.rope_local_base_freq = get_val("rope_local_base_freq")
                        .and_then(JsonValue::as_f64)
                        .map(|v| v as f32);
                    metadata.num_experts = get_val("num_local_experts")
                        .or_else(|| get_val("num_experts"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.num_experts_per_tok = get_val("num_experts_per_tok")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.norm_topk_prob = get_val("norm_topk_prob")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(true);
                    metadata.moe_intermediate_size = get_val("moe_intermediate_size")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as usize);
                    if let Some(eps) = get_val("rms_norm_eps").and_then(JsonValue::as_f64) {
                        metadata.rms_norm_eps = eps as f32;
                    }
                    if let Some(theta) =
                        get_val("rope_theta")
                            .and_then(JsonValue::as_f64)
                            .or_else(|| {
                                rope_params
                                    .and_then(|r| r.get("rope_theta"))
                                    .and_then(JsonValue::as_f64)
                            })
                    {
                        metadata.rope_theta = theta as f32;
                    }
                    if let Some(prf) = get_val("partial_rotary_factor")
                        .and_then(JsonValue::as_f64)
                        .or_else(|| {
                            rope_params
                                .and_then(|r| r.get("partial_rotary_factor"))
                                .and_then(JsonValue::as_f64)
                        })
                        && prf > 0.0
                        && prf <= 1.0
                    {
                        metadata.partial_rotary_factor = prf as f32;
                    }
                    metadata.bos_token_id = get_val("bos_token_id")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as u32);
                    metadata.eos_token_id = get_val("eos_token_id").and_then(|v| {
                        v.as_u64().map(|n| n as u32).or_else(|| {
                            v.as_array()
                                .and_then(|arr| arr.first())
                                .and_then(JsonValue::as_u64)
                                .map(|n| n as u32)
                        })
                    });
                    metadata.max_position_embeddings = get_val("max_position_embeddings")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as u32);
                    metadata.quantization_method = cfg
                        .get("quantization_config")
                        .and_then(JsonValue::as_object)
                        .and_then(|q| q.get("quant_method"))
                        .and_then(JsonValue::as_str)
                        .map(str::to_string);
                    metadata.hc_count =
                        get_val("hc_count").and_then(JsonValue::as_u64).unwrap_or(0) as usize;
                    metadata.hc_lowrank = get_val("hc_lowrank")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.shared_expert_intermediate_size =
                        get_val("shared_expert_intermediate_size")
                            .and_then(JsonValue::as_u64)
                            .unwrap_or(0) as usize;
                    metadata.ple_layer_ids = get_val("ple_layer_ids")
                        .and_then(JsonValue::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(JsonValue::as_u64)
                                .map(|v| v as usize)
                                .collect()
                        })
                        .unwrap_or_default();
                    metadata.ngram_size = get_val("ngram_size")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.heads_per_ngram = get_val("heads_per_ngram")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.split_ngram_parts = get_val("split_ngram_parts")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.ple_conv_kernel_size = get_val("ple_conv_kernel_size")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.indexer_budget = get_val("indexer_budget")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.indexer_compress_ratio = get_val("indexer_compress_ratio")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0)
                        as usize;
                    metadata.indexer_n_heads = get_val("indexer_n_heads")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.indexer_kv_heads = get_val("indexer_kv_heads")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.indexer_head_dim = get_val("indexer_head_dim")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.output_gate_type = get_val("output_gate_type")
                        .and_then(JsonValue::as_str)
                        .map(str::to_string);
                    metadata.linear_attention = parse_linear_attention_config(
                        &cfg,
                        text_cfg,
                        &metadata.layer_types,
                        metadata.layer_count as usize,
                        &metadata.model_type,
                    )?;
                }
            }
        }
        metadata.has_fused_3d_experts = has_fused_3d_experts;

        let mut ple_shards: HashMap<usize, Vec<PleShardEntry>> =
            HashMap::with_capacity(ple_parts_by_layer.len());
        for (layer_idx, mut parts) in ple_parts_by_layer {
            parts.sort_by_key(|(part_idx, _)| *part_idx);
            let first_rows = parts[0].1.rows;
            let first_dim = parts[0].1.dim;
            if first_rows == 0 || first_dim == 0 {
                return Err(LoaderError::InvalidFormat(format!(
                    "layer {layer_idx} PLE shard_0 has zero dimension ({first_rows}x{first_dim})"
                )));
            }
            let last_idx = parts.len() - 1;
            for (expected_idx, (part_idx, entry)) in parts.iter().enumerate() {
                if *part_idx != expected_idx {
                    return Err(LoaderError::InvalidFormat(format!(
                        "layer {layer_idx} PLE shards must be contiguous 0..{}; found shard_{part_idx} at position {expected_idx}",
                        parts.len()
                    )));
                }
                if entry.dim != first_dim {
                    return Err(LoaderError::InvalidFormat(format!(
                        "layer {layer_idx} PLE shard_{part_idx} dim {} does not match shard_0 dim {first_dim}",
                        entry.dim
                    )));
                }
                if entry.rows == 0 {
                    return Err(LoaderError::InvalidFormat(format!(
                        "layer {layer_idx} PLE shard_{part_idx} has zero rows"
                    )));
                }
                if expected_idx < last_idx && entry.rows != first_rows {
                    return Err(LoaderError::InvalidFormat(format!(
                        "layer {layer_idx} PLE shard_{part_idx} rows {} does not match shard_0 rows {first_rows}",
                        entry.rows
                    )));
                }
                if expected_idx == last_idx && entry.rows > first_rows {
                    return Err(LoaderError::InvalidFormat(format!(
                        "layer {layer_idx} final PLE shard_{part_idx} rows {} exceeds shard_0 rows {first_rows}",
                        entry.rows
                    )));
                }
            }
            ple_shards.insert(layer_idx, parts.into_iter().map(|(_, e)| e).collect());
        }

        Ok(Self {
            shards,
            metadata,
            entries,
            entry_index,
            ple_shards,
        })
    }
    /// Returns the ordered PLE shard descriptors for a 0-indexed layer (host-mmap only).
    pub fn ple_shard_entries(&self, layer_idx: usize) -> Option<&[PleShardEntry]> {
        self.ple_shards.get(&layer_idx).map(Vec::as_slice)
    }

    /// Zero-copy lookup of a single BF16 PLE row (`dim * 2` bytes) directly from the host mmap.
    ///
    /// SafeTensors `data_offsets` are only guaranteed to be byte-aligned, so callers must decode
    /// BF16 lanes via `u16::from_le_bytes` (or copy) rather than casting `&[u8]` to `&[u16]`.
    pub fn ple_shard_row_bf16(&self, layer_idx: usize, global_row: usize) -> Option<&[u8]> {
        let parts = self.ple_shards.get(&layer_idx)?;
        let first_rows = parts.first()?.rows;
        if first_rows == 0 {
            return None;
        }
        let part_idx = global_row / first_rows;
        let local_row = global_row % first_rows;
        let entry = parts.get(part_idx)?;
        if local_row >= entry.rows {
            return None;
        }
        let row_bytes = entry.dim.checked_mul(2)?;
        let row_rel = local_row.checked_mul(row_bytes)?;
        let row_end = row_rel.checked_add(row_bytes)?;
        if row_end > entry.byte_len {
            return None;
        }
        let abs_offset = entry.byte_offset.checked_add(row_rel)?;
        self.shards
            .get(entry.shard_idx)?
            .raw_slice(abs_offset, row_bytes)
    }

    fn tensor_location(&self, name: &str) -> Result<(&WeightMap, &TensorEntry), LoaderError> {
        let &(shard_idx, entry_idx) = self
            .entry_index
            .get(name)
            .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
        let shard = &self.shards[shard_idx];
        let entry = &self.entries[entry_idx];
        Ok((shard, entry))
    }
}

impl ModelFormatLoader for SafeTensorsLoader {
    fn format(&self) -> ModelFormat {
        self.metadata.format
    }

    fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    fn tensor_entries(&self) -> &[TensorEntry] {
        &self.entries
    }

    fn weights_slice(&self, name: &str) -> Result<&[u8], LoaderError> {
        let (shard, entry) = self.tensor_location(name)?;
        let start = entry.data_offset as usize;
        let end = start + entry.byte_len;
        Ok(&shard.mmap[start..end])
    }

    fn advise_tensor(&self, name: &str, hint: AdviceHint) -> Result<(), LoaderError> {
        let (shard, entry) = self.tensor_location(name)?;
        shard.advise(entry.data_offset as usize, entry.byte_len, hint)?;
        Ok(())
    }
    fn advise_streaming(&self, name: &str, hint: AdviceHint) -> Result<(), LoaderError> {
        let (shard, entry) = self.tensor_location(name)?;
        shard.advise_mapping(entry.data_offset as usize, entry.byte_len, hint)?;
        Ok(())
    }

    fn ple_shard_store(&self) -> Option<PleShardStore> {
        if self.ple_shards.is_empty() {
            return None;
        }
        let mut shard_remap: HashMap<usize, usize> = HashMap::new();
        let mut compact_shards: Vec<std::sync::Arc<WeightMap>> = Vec::new();
        let mut remapped_ple: HashMap<usize, Vec<PleShardEntry>> =
            HashMap::with_capacity(self.ple_shards.len());
        for (&layer_idx, parts) in &self.ple_shards {
            let mut out_parts = Vec::with_capacity(parts.len());
            for entry in parts {
                let new_idx = *shard_remap.entry(entry.shard_idx).or_insert_with(|| {
                    let idx = compact_shards.len();
                    compact_shards.push(std::sync::Arc::clone(&self.shards[entry.shard_idx]));
                    idx
                });
                let mut cloned = *entry;
                cloned.shard_idx = new_idx;
                out_parts.push(cloned);
            }
            remapped_ple.insert(layer_idx, out_parts);
        }
        Some(PleShardStore {
            shards: compact_shards,
            ple_shards: remapped_ple,
        })
    }
}

pub fn detect_format<P: AsRef<Path>>(path: P) -> ModelFormat {
    let path = path.as_ref();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if name.ends_with(".oktin") || name.ends_with(".inf") {
        return ModelFormat::OktinNative;
    }
    if name.ends_with(".safetensors.index.json") {
        return ModelFormat::SafeTensorsSharded;
    }
    if name.ends_with(".safetensors") {
        return ModelFormat::SafeTensors;
    }

    // Fallback magic inspection
    if let Ok(mut f) = File::open(path) {
        use std::io::Read;
        let mut buf = [0u8; 8];
        if f.read_exact(&mut buf).is_ok() && buf == MAGIC {
            return ModelFormat::OktinNative;
        }
    }
    ModelFormat::Unknown
}

pub fn open_model_auto<P: AsRef<Path>>(path: P) -> Result<Box<dyn ModelFormatLoader>, LoaderError> {
    let path = path.as_ref();
    match detect_format(path) {
        ModelFormat::OktinNative => Ok(Box::new(MappedModel::open(path)?)),
        ModelFormat::SafeTensors | ModelFormat::SafeTensorsSharded => {
            Ok(Box::new(SafeTensorsLoader::open(path)?))
        }
        ModelFormat::Unknown => Err(LoaderError::InvalidFormat(format!(
            "unrecognized model format: {}",
            path.display()
        ))),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TierMemoryEstimate {
    pub tier: &'static str,
    pub bpw: f32,
    pub weights_mb: f64,
    pub kv_k8v4_mb: f64,
    pub total_mb: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInspection {
    pub path: String,
    pub format: ModelFormat,
    pub model_type: String,
    pub arch: crate::arch::ModelArch,
    pub supported: bool,
    pub reasons: Vec<String>,
    pub warnings: Vec<String>,
    pub tensor_count: usize,
    pub dtypes: Vec<String>,
    pub param_count_2d: u64,
    pub param_count_1d: u64,
    pub layer_count: u32,
    pub hidden_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub has_tokenizer_json: bool,
    pub has_fused_qkv: bool,
    pub has_fused_gate_up: bool,
    pub has_moe_tensors: bool,
    pub estimates: Vec<TierMemoryEstimate>,
}

/// Header-only model inspection (never mmaps or reads weight payloads).
/// Tolerates unsupported dtypes (`F8_E4M3`, `I32`, `BOOL`, etc.) and 0-D scalar tensors.
pub fn inspect_model_headers<P: AsRef<Path>>(
    path: P,
    ctx_len: usize,
) -> Result<ModelInspection, LoaderError> {
    use std::io::Read;

    let path = path.as_ref();
    let format = detect_format(path);
    let mut tensor_names: Vec<String> = Vec::new();
    let mut dtypes: Vec<String> = Vec::new();
    let mut param_count_2d: u64 = 0;
    let mut param_count_1d: u64 = 0;
    let mut reasons: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    let (shard_paths, parent_dir) = match format {
        ModelFormat::SafeTensors => (
            vec![path.to_path_buf()],
            path.parent().unwrap_or(Path::new(".")),
        ),
        ModelFormat::SafeTensorsSharded => {
            let text = fs::read_to_string(path)?;
            let root = parse_json(&text).map_err(LoaderError::InvalidFormat)?;
            let weight_map = root
                .as_object()
                .and_then(|o| o.get("weight_map"))
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    LoaderError::InvalidFormat("index.json missing weight_map".to_string())
                })?;
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            let mut sp = Vec::new();
            for val in weight_map.values() {
                if let Some(fname) = val.as_str() {
                    let mut comps = Path::new(fname).components();
                    if !matches!(
                        (comps.next(), comps.next()),
                        (Some(std::path::Component::Normal(_)), None)
                    ) {
                        return Err(LoaderError::InvalidFormat(format!(
                            "invalid shard filename in weight_map: {fname}"
                        )));
                    }
                    let p = parent.join(fname);
                    if !sp.contains(&p) {
                        sp.push(p);
                    }
                }
            }
            (sp, parent)
        }
        ModelFormat::OktinNative => {
            let mapped = MappedModel::open(path)?;
            let m = mapped.metadata();
            for e in mapped.tensor_entries() {
                tensor_names.push(e.name.clone());
                let elems: u64 = e.shape.iter().map(|&d| d as u64).product();
                if e.shape.len() >= 2 {
                    param_count_2d = param_count_2d.saturating_add(elems);
                } else {
                    param_count_1d = param_count_1d.saturating_add(elems);
                }
                let dt = format!("{:?}", e.dtype);
                if !dtypes.contains(&dt) {
                    dtypes.push(dt);
                }
            }
            let head_dim = m
                .hidden_size
                .checked_div(m.num_attention_heads)
                .unwrap_or(0) as usize;
            let estimates = compute_tier_estimates(
                param_count_2d,
                param_count_1d,
                m.layer_count as usize,
                m.num_key_value_heads as usize,
                head_dim,
                ctx_len,
            );
            let has_tok = path
                .parent()
                .map(|p| p.join("tokenizer.json").exists())
                .unwrap_or(false);
            return Ok(ModelInspection {
                path: path.display().to_string(),
                format,
                model_type: "oktin".to_string(),
                arch: crate::arch::ModelArch::Unknown,
                supported: true,
                reasons,
                warnings,
                tensor_count: tensor_names.len(),
                dtypes,
                param_count_2d,
                param_count_1d,
                layer_count: m.layer_count,
                hidden_size: m.hidden_size,
                num_heads: m.num_attention_heads,
                num_kv_heads: m.num_key_value_heads,
                head_dim,
                num_experts: 0,
                num_experts_per_tok: 0,
                has_tokenizer_json: has_tok,
                has_fused_qkv: false,
                has_fused_gate_up: false,
                has_moe_tensors: false,
                estimates,
            });
        }
        ModelFormat::Unknown => {
            return Err(LoaderError::InvalidFormat(format!(
                "unrecognized model format: {}",
                path.display()
            )));
        }
    };

    const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;
    for sp in &shard_paths {
        let mut f = File::open(sp).map_err(|err| {
            LoaderError::InvalidFormat(format!(
                "missing or unreadable shard '{}': {err}",
                sp.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(&sp.display().to_string())
            ))
        })?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = usize::try_from(u64::from_le_bytes(len_buf))
            .map_err(|_| LoaderError::InvalidFormat("header_len overflow".to_string()))?;
        if header_len > MAX_HEADER_BYTES {
            return Err(LoaderError::InvalidFormat(
                "safetensors header_len exceeds 100 MiB safety cap".to_string(),
            ));
        }
        let file_len = f.metadata().map_err(LoaderError::Io)?.len();
        if (header_len as u64) > file_len.saturating_sub(8) {
            return Err(LoaderError::InvalidFormat(
                "safetensors header_len exceeds file size".to_string(),
            ));
        }
        let mut header_bytes = vec![0u8; header_len];
        f.read_exact(&mut header_bytes)?;
        let header_str = std::str::from_utf8(&header_bytes)
            .map_err(|e| LoaderError::InvalidFormat(format!("invalid UTF-8 header: {e}")))?;
        let root = parse_json(header_str).map_err(LoaderError::InvalidFormat)?;
        let obj = root.as_object().ok_or_else(|| {
            LoaderError::InvalidFormat("safetensors header is not an object".to_string())
        })?;
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            tensor_names.push(name.clone());
            if let Some(t_obj) = val.as_object() {
                if let Some(dt) = t_obj.get("dtype").and_then(JsonValue::as_str)
                    && !dtypes.iter().any(|d| d == dt)
                {
                    dtypes.push(dt.to_string());
                }
                if let Some(shape_arr) = t_obj.get("shape").and_then(JsonValue::as_array) {
                    let ndim = shape_arr.len();
                    let elems: u64 = shape_arr
                        .iter()
                        .filter_map(JsonValue::as_u64)
                        .fold(1u64, |acc, d| acc.saturating_mul(d));
                    if ndim >= 2 {
                        param_count_2d = param_count_2d.saturating_add(elems);
                    } else if ndim == 1 {
                        param_count_1d = param_count_1d.saturating_add(elems);
                    }
                }
            }
        }
    }

    let mut model_type = String::new();
    let mut layer_count: u32 = 0;
    let mut hidden_size: u32 = 0;
    let mut num_heads: u32 = 0;
    let mut num_kv_heads: u32 = 0;
    let mut head_dim: usize = 0;
    let mut num_experts: usize = 0;
    let mut num_experts_per_tok: usize = 0;
    let mut has_vision_config = false;
    let mut has_auto_map = false;
    let mut quant_method: Option<String> = None;

    let config_path = parent_dir.join("config.json");
    if let Ok(cfg_text) = fs::read_to_string(&config_path)
        && let Ok(JsonValue::Object(cfg)) = parse_json(&cfg_text)
    {
        let text_cfg = cfg.get("text_config").and_then(JsonValue::as_object);
        let get_val = |k: &str| cfg.get(k).or_else(|| text_cfg.and_then(|t| t.get(k)));
        model_type = cfg
            .get("model_type")
            .and_then(JsonValue::as_str)
            .or_else(|| {
                text_cfg
                    .and_then(|t| t.get("model_type"))
                    .and_then(JsonValue::as_str)
            })
            .unwrap_or("")
            .to_string();
        layer_count = get_val("num_hidden_layers")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u32;
        hidden_size = get_val("hidden_size")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u32;
        num_heads = get_val("num_attention_heads")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u32;
        num_kv_heads = get_val("num_key_value_heads")
            .and_then(JsonValue::as_u64)
            .unwrap_or(num_heads as u64) as u32;
        head_dim = get_val("head_dim")
            .and_then(JsonValue::as_u64)
            .map(|v| v as usize)
            .unwrap_or_else(|| hidden_size.checked_div(num_heads).unwrap_or(0) as usize);
        num_experts = get_val("num_local_experts")
            .or_else(|| get_val("num_experts"))
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as usize;
        num_experts_per_tok = get_val("num_experts_per_tok")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as usize;
        has_vision_config = cfg.contains_key("vision_config");
        has_auto_map = cfg.contains_key("auto_map");
        quant_method = cfg
            .get("quantization_config")
            .and_then(JsonValue::as_object)
            .and_then(|q| q.get("quant_method"))
            .and_then(JsonValue::as_str)
            .map(str::to_string);
    } else {
        warnings.push("config.json not found alongside safetensors file".to_string());
    }

    let arch = crate::arch::ModelArch::from_model_type(&model_type);
    if !model_type.is_empty() && !arch.is_supported() {
        reasons.push(format!("unsupported model_type '{model_type}'"));
    }
    let has_fused_qkv = tensor_names.iter().any(|n| n.ends_with(".qkv_proj.weight"));
    let has_fused_gate_up = tensor_names
        .iter()
        .any(|n| n.ends_with(".gate_up_proj.weight") || n.ends_with(".experts.gate_up_proj"));
    let has_moe_tensors = tensor_names
        .iter()
        .any(|n| n.contains(".experts.") || n.contains(".block_sparse_moe."));
    let has_quant_tensors = tensor_names.iter().any(|n| {
        n.ends_with(".qweight") || n.ends_with(".qzeros") || n.ends_with(".weight_scale_inv")
    });
    let has_fp8_dtype = dtypes.iter().any(|d| d.starts_with("F8_"));
    let has_vision_tensors = tensor_names.iter().any(|n| {
        n.contains("vision_tower.") || n.contains("visual.") || n.contains("vision_model.")
    });
    let has_tokenizer_json = parent_dir.join("tokenizer.json").exists()
        || parent_dir
            .join("tokenizer-compat")
            .join("tokenizer.json")
            .exists()
        || (parent_dir.join("vocab.json").exists() && parent_dir.join("merges.txt").exists());

    if let Some(ref qm) = quant_method {
        reasons.push(format!(
            "pre-quantized checkpoint ({qm}) is not natively executed; pull the BF16/FP16 base repo and run with --quant q4"
        ));
    } else if has_quant_tensors || has_fp8_dtype {
        reasons.push(
            "checkpoint contains packed quantized/FP8 tensors; pull the BF16/FP16 base repo and run with --quant q4"
                .to_string(),
        );
    }
    if has_vision_config || has_vision_tensors {
        warnings.push(
            "checkpoint includes vision tower weights; Oktin runs text-only inference".to_string(),
        );
        if !tensor_names.iter().any(|n| n.contains("language_model."))
            && arch == crate::arch::ModelArch::Unknown
        {
            reasons.push(
                "multimodal vision-language architecture is outside text-only scope".to_string(),
            );
        }
    }
    if has_auto_map {
        warnings.push("config.json declares auto_map (custom Python modeling code); Oktin ignores Python code".to_string());
        if arch == crate::arch::ModelArch::Unknown {
            reasons.push("custom auto_map architecture is not built in".to_string());
        }
    }
    let has_q = tensor_names.iter().any(|n| n.ends_with(".q_proj.weight")) || has_fused_qkv;
    let has_mlp = tensor_names
        .iter()
        .any(|n| n.ends_with(".gate_proj.weight"))
        || has_fused_gate_up
        || has_moe_tensors;
    if !has_q || !has_mlp {
        reasons.push(
            "missing standard attention/MLP projection tensors (q_proj/qkv_proj and gate_proj/gate_up_proj/experts)".to_string(),
        );
    }
    if !has_tokenizer_json {
        warnings.push("tokenizer.json not found in model directory".to_string());
    }

    let estimates = compute_tier_estimates(
        param_count_2d,
        param_count_1d,
        layer_count as usize,
        num_kv_heads as usize,
        head_dim,
        ctx_len,
    );

    Ok(ModelInspection {
        path: path.display().to_string(),
        format,
        model_type,
        arch,
        supported: reasons.is_empty(),
        reasons,
        warnings,
        tensor_count: tensor_names.len(),
        dtypes,
        param_count_2d,
        param_count_1d,
        layer_count,
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        num_experts,
        num_experts_per_tok,
        has_tokenizer_json,
        has_fused_qkv,
        has_fused_gate_up,
        has_moe_tensors,
        estimates,
    })
}

fn compute_tier_estimates(
    params_2d: u64,
    params_1d: u64,
    n_layers: usize,
    kv_heads: usize,
    head_dim: usize,
    ctx_len: usize,
) -> Vec<TierMemoryEstimate> {
    let kv_dim = kv_heads.saturating_mul(head_dim);
    let kv_k8v4_bytes =
        (n_layers as f64) * (ctx_len as f64) * (1.5 * kv_dim as f64 + 8.0 * kv_heads as f64);
    let kv_k8v4_mb = kv_k8v4_bytes / (1024.0 * 1024.0);
    let norm_bytes = (params_1d as f64) * 2.0;
    const TIERS: [(&str, f32, f64); 7] = [
        ("bf16", 16.0, 2.0),
        ("q8", 8.25, 66.0 / 64.0),
        ("q6", 6.25, 50.0 / 64.0),
        ("q5", 5.25, 42.0 / 64.0),
        ("q4", 4.25, 34.0 / 64.0),
        ("q3", 3.25, 26.0 / 64.0),
        ("q2", 2.25, 18.0 / 64.0),
    ];
    TIERS
        .into_iter()
        .map(|(tier, bpw, bpp)| {
            let weights_mb = ((params_2d as f64) * bpp + norm_bytes) / (1024.0 * 1024.0);
            TierMemoryEstimate {
                tier,
                bpw,
                weights_mb,
                kv_k8v4_mb,
                total_mb: weights_mb + kv_k8v4_mb + 64.0,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_model_path(name: &str, ext: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        std::env::temp_dir().join(format!("oktin_test_{name}_{nanos}.{ext}"))
    }

    #[test]
    fn test_open_and_read_zero_copy_weights() {
        let path = temp_model_path("valid", "oktin");
        let header = ModelHeader::new(4, 4096, 32, 32000, 64);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&header.to_bytes());
        bytes.resize(64, 0);
        let payload = b"OKTIN_WEIGHTS_PAYLOAD_0123456789";
        bytes.extend_from_slice(payload);

        {
            let mut file = File::create(&path).expect("create");
            file.write_all(&bytes).expect("write");
        }

        let mapped = MappedModel::open(&path).expect("open");
        assert_eq!(mapped.header().tensor_count, 4);
        assert_eq!(mapped.header().hidden_size, 4096);
        assert_eq!(mapped.header().layer_count, 32);
        assert_eq!(mapped.header().vocab_size, 32000);
        assert_eq!(mapped.header().data_offset, 64);
        assert_eq!(mapped.data_len(), payload.len());
        assert_eq!(
            mapped.weights_slice(0, payload.len()).expect("slice"),
            payload
        );
        assert_eq!(mapped.weights_slice(6, 7).expect("subslice"), b"WEIGHTS");
        mapped
            .advise_range(64, payload.len(), AdviceHint::WillNeed)
            .expect("madvise");

        let err = mapped.weights_slice(payload.len(), 1).unwrap_err();
        assert!(matches!(err, LoaderError::OutOfBounds { .. }));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_oktin_tensor_directory_and_trait() {
        let path = temp_model_path("dir", "oktin");
        let tensor_name = b"model.layers.0.self_attn.q_proj.weight";
        let payload = [1u8, 2, 3, 4, 5, 6, 7, 8];

        // Build directory at offset 64, payload aligned at offset 4096
        let payload_offset: u64 = 4096;
        let mut dir_buf = Vec::new();
        dir_buf.extend_from_slice(&DIR_MAGIC);
        dir_buf.extend_from_slice(&1u32.to_le_bytes()); // entry_count = 1
        dir_buf.extend_from_slice(&(tensor_name.len() as u16).to_le_bytes());
        dir_buf.extend_from_slice(tensor_name);
        dir_buf.push(TensorDtype::F16 as u8);
        dir_buf.push(2); // ndim = 2
        dir_buf.extend_from_slice(&2u64.to_le_bytes());
        dir_buf.extend_from_slice(&2u64.to_le_bytes());
        dir_buf.extend_from_slice(&payload_offset.to_le_bytes());
        dir_buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        dir_buf.push(0); // no quant_meta

        let header = ModelHeader::new(1, 2, 1, 16, 64);
        let mut file_buf = Vec::new();
        file_buf.extend_from_slice(&header.to_bytes());
        file_buf.resize(64, 0);
        file_buf.extend_from_slice(&dir_buf);
        file_buf.resize(payload_offset as usize, 0);
        file_buf.extend_from_slice(&payload);

        fs::write(&path, &file_buf).expect("write");

        let loader = open_model_auto(&path).expect("auto open");
        assert_eq!(loader.format(), ModelFormat::OktinNative);
        assert_eq!(loader.tensor_entries().len(), 1);
        assert_eq!(
            loader.tensor_entries()[0].name,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(loader.tensor_entries()[0].shape, vec![2, 2]);
        assert_eq!(
            loader
                .weights_slice("model.layers.0.self_attn.q_proj.weight")
                .expect("tensor slice"),
            &payload
        );
        loader
            .advise_tensor(
                "model.layers.0.self_attn.q_proj.weight",
                AdviceHint::DontNeed,
            )
            .expect("advise");

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn release_consumed_ranges_across_native_and_sharded_models() {
        let dir = temp_model_dir("advice");
        let bytes = vec![0x21; 256 * 1024];
        let path = dir.join("weights.oktin");
        let specs = [TensorSpec {
            name: "w".into(),
            dtype: TensorDtype::BF16,
            shape: vec![bytes.len() / 2],
            data: bytes.clone(),
            quant_meta: None,
        }];
        fs::write(&path, build_oktin_file(2, 1, 16, &specs)).unwrap();
        let index = dir.join("model.safetensors.index.json");
        fs::write(
            &index,
            r#"{"weight_map":{"w":"a.safetensors","v":"b.safetensors"}}"#,
        )
        .unwrap();
        for (file, key, n) in [("a.safetensors", "w", 0x21), ("b.safetensors", "v", 0x42)] {
            let header = format!(
                r#"{{"{key}":{{"dtype":"BF16","shape":[131072],"data_offsets":[0,262144]}}}}"#
            );
            let mut out = (header.len() as u64).to_le_bytes().to_vec();
            out.extend_from_slice(header.as_bytes());
            out.resize(out.len() + bytes.len(), n);
            fs::write(dir.join(file), out).unwrap();
        }
        for file in [path, index] {
            let model = open_model_auto(&file).unwrap();
            assert_eq!(model.weights_slice("w").unwrap(), bytes);
            model.advise_streaming("w", AdviceHint::DontNeed).unwrap();
            assert_eq!(model.weights_slice("w").unwrap(), bytes);
            model.advise_tensor("w", AdviceHint::DontNeed).unwrap();
            assert_eq!(model.weights_slice("w").unwrap(), bytes);
            if model.format() == ModelFormat::SafeTensorsSharded {
                assert!(model.weights_slice("v").unwrap().iter().all(|&b| b == 0x42));
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn test_safetensors_zero_copy_loader() {
        let path = temp_model_path("model", "safetensors");
        let header_json = r#"{"__metadata__":{"format":"pt"},"w.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]}}"#;
        let header_bytes = header_json.as_bytes();
        let payload = [42u8; 16];

        let mut buf = Vec::new();
        buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_bytes);
        buf.extend_from_slice(&payload);
        fs::write(&path, &buf).expect("write safetensors");

        let loader = open_model_auto(&path).expect("open safetensors");
        assert_eq!(loader.format(), ModelFormat::SafeTensors);
        assert_eq!(loader.tensor_entries().len(), 1);
        assert_eq!(loader.tensor_entries()[0].dtype, TensorDtype::F16);
        assert_eq!(loader.tensor_entries()[0].shape, vec![2, 4]);
        assert_eq!(loader.weights_slice("w.weight").expect("slice"), &payload);
        loader
            .advise_tensor("w.weight", AdviceHint::WillNeed)
            .expect("advise");

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_reject_invalid_magic_and_short_file() {
        let err = ModelHeader::from_bytes(&[0u8; 16]).unwrap_err();
        assert!(matches!(err, LoaderError::FileTooShort { .. }));

        let mut bad = [0u8; HEADER_SIZE];
        bad[0..8].copy_from_slice(b"BADMAGIC");
        let err = ModelHeader::from_bytes(&bad).unwrap_err();
        assert!(matches!(err, LoaderError::InvalidMagic(_)));
    }

    #[test]
    fn test_reject_unsupported_version_and_bad_offset() {
        let mut bad_ver = ModelHeader::new(1, 128, 2, 1000, 32).to_bytes();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        let err = ModelHeader::from_bytes(&bad_ver).unwrap_err();
        assert!(matches!(err, LoaderError::UnsupportedVersion(99)));

        let path = temp_model_path("bad_offset", "oktin");
        let bad_off = ModelHeader::new(1, 128, 2, 1000, 1024).to_bytes();
        fs::write(&path, bad_off).expect("write");
        let err = MappedModel::open(&path).unwrap_err();
        assert!(matches!(err, LoaderError::InvalidDataOffset { .. }));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_build_oktin_file_with_large_directory() {
        let specs: Vec<TensorSpec> = (0..100)
            .map(|i| TensorSpec {
                name: format!("model.layers.{i}.self_attn.q_proj.weight"),
                dtype: TensorDtype::F32,
                shape: vec![2, 2],
                data: (i as f32).to_le_bytes().repeat(4),
                quant_meta: None,
            })
            .collect();
        let bytes = build_oktin_file(2, 100, 16, &specs);
        let path = temp_model_path("large_dir", "oktin");
        fs::write(&path, bytes).expect("write");
        let loader = MappedModel::open(&path).expect("open");
        assert_eq!(loader.tensor_entries().len(), 100);
        for i in [0usize, 50, 99] {
            let name = format!("model.layers.{i}.self_attn.q_proj.weight");
            let slice = ModelFormatLoader::weights_slice(&loader, &name).expect("slice");
            let first = f32::from_le_bytes(slice[0..4].try_into().unwrap());
            assert_eq!(first, i as f32);
        }
        let _ = fs::remove_file(&path);
    }

    fn temp_model_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("oktin_arch_test_{tag}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_minimal_safetensors(dir: &Path) -> PathBuf {
        let path = dir.join("model.safetensors");
        let header_json = r#"{"w.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_json.as_bytes());
        buf.extend_from_slice(&[42u8; 16]);
        fs::write(&path, &buf).expect("write safetensors");
        path
    }

    fn assert_unsupported(path: &Path, expected_fragments: &[&str]) {
        let err = match open_model_auto(path) {
            Ok(_) => panic!("expected UnsupportedArchitecture, but model loaded"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(
            matches!(&err, LoaderError::UnsupportedArchitecture { .. }),
            "expected UnsupportedArchitecture, got {err:?}"
        );
        for fragment in expected_fragments {
            assert!(msg.contains(fragment), "expected '{fragment}' in '{msg}'");
        }
    }

    #[test]
    fn test_detect_qwen35_conditional_generation_capabilities() {
        let dir = temp_model_dir("qwen35");
        let config = r#"{
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "vision_config": {"hidden_size": 1280},
            "text_config": {
                "model_type": "qwen3_5",
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "full_attention_interval": 4,
                "attn_output_gate": true
            }
        }"#;
        fs::write(dir.join("config.json"), config).expect("write config");
        let path = write_minimal_safetensors(&dir);

        let loader = open_model_auto(&path).expect("qwen3_5 should load for capability routing");
        let meta = loader.metadata();
        assert!(meta.has_vision);
        assert!(meta.has_linear_attention);
        assert!(meta.capabilities.iter().any(|c| c == "hybrid-linear"));
        assert!(meta.capabilities.iter().any(|c| c == "vision-language"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_detect_hybrid_linear_attention_config() {
        let dir = temp_model_dir("gdn");
        let config = r#"{
            "model_type": "qwen3_5_text",
            "architectures": ["Qwen3_5ForCausalLM"],
            "text_config": {
                "num_hidden_layers": 3,
                "layer_types": ["linear_attention", "linear_attention", "full_attention"],
                "linear_attn_config": {"linear_conv_kernel_dim": 4},
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128
            }
        }"#;
        fs::write(dir.join("config.json"), config).expect("write config");
        let path = write_minimal_safetensors(&dir);

        let loader = open_model_auto(&path).expect("hybrid linear config should load");
        let meta = loader.metadata();
        assert!(meta.has_linear_attention);
        assert_eq!(meta.layer_types.len(), 3);
        assert!(meta.capabilities.iter().any(|c| c == "hybrid-linear"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_detect_encoder_classifier_and_multimodal_configs() {
        let dir_bert = temp_model_dir("bert");
        fs::write(
            dir_bert.join("config.json"),
            r#"{"model_type":"bert","architectures":["BertModel"],"hidden_size":384}"#,
        )
        .expect("write config");
        let loader = open_model_auto(write_minimal_safetensors(&dir_bert)).expect("bert load");
        assert!(!loader.metadata().is_causal);
        assert!(
            loader
                .metadata()
                .capabilities
                .iter()
                .any(|c| c == "embedding")
        );
        let _ = fs::remove_dir_all(&dir_bert);

        let dir_cls = temp_model_dir("qwen3_cls");
        fs::write(
            dir_cls.join("config.json"),
            r#"{"model_type":"qwen3","architectures":["Qwen3ForSequenceClassification"],"num_labels":2}"#,
        )
        .expect("write config");
        let loader = open_model_auto(write_minimal_safetensors(&dir_cls)).expect("cls load");
        assert_eq!(loader.metadata().num_labels, Some(2));
        assert!(
            loader
                .metadata()
                .capabilities
                .iter()
                .any(|c| c == "classification")
        );
        assert!(loader.metadata().capabilities.iter().any(|c| c == "rerank"));
        let _ = fs::remove_dir_all(&dir_cls);

        let dir_wh = temp_model_dir("whisper");
        fs::write(
            dir_wh.join("config.json"),
            r#"{"model_type":"whisper","architectures":["WhisperForConditionalGeneration"]}"#,
        )
        .expect("write config");
        let loader = open_model_auto(write_minimal_safetensors(&dir_wh)).expect("whisper load");
        assert!(loader.metadata().has_audio);
        assert!(
            loader
                .metadata()
                .capabilities
                .iter()
                .any(|c| c == "audio-asr")
        );
        let _ = fs::remove_dir_all(&dir_wh);
    }

    #[test]
    fn test_reject_unknown_model_type() {
        let dir = temp_model_dir("unknown_arch");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"future_arch","architectures":["FutureArchForCausalLM"]}"#,
        )
        .expect("write config");
        let path = write_minimal_safetensors(&dir);

        assert_unsupported(&path, &["unsupported model_type", "qwen2"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_supported_config_still_loads() {
        let dir = temp_model_dir("qwen2");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"hidden_size":2048}"#,
        )
        .expect("write config");
        let path = write_minimal_safetensors(&dir);

        let loader = open_model_auto(&path).expect("supported config should load");
        assert_eq!(loader.metadata().hidden_size, 2048);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_missing_config_remains_backward_compatible() {
        let dir = temp_model_dir("no_config");
        let path = write_minimal_safetensors(&dir);

        let loader = open_model_auto(&path).expect("missing config should still load");
        assert_eq!(loader.tensor_entries().len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    fn write_named_safetensors(path: &Path, tensors: &[(&str, &[u8])]) {
        let mut header = String::from("{");
        let mut offset = 0usize;
        let mut payload: Vec<u8> = Vec::new();
        for (i, (name, data)) in tensors.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[{offset},{}]}}",
                offset + data.len()
            ));
            offset += data.len();
            payload.extend_from_slice(data);
        }
        header.push('}');
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        buf.extend_from_slice(&payload);
        fs::write(path, &buf).expect("write safetensors");
    }

    #[test]
    fn qwen3_vl_keeps_vision_weights_and_normalizes_decoder_names() {
        let dir = temp_model_dir("qwen3_vl");
        let path = dir.join("model.safetensors");
        fs::write(dir.join("config.json"),r#"{"model_type":"qwen3_vl","text_config":{"model_type":"qwen3_vl_text","hidden_size":4096},"vision_config":{}}"#).unwrap();
        write_named_safetensors(
            &path,
            &[
                ("model.visual.pos_embed.weight", &[1, 2, 3, 4]),
                ("model.language_model.norm.weight", &[4, 3, 2, 1]),
            ],
        );
        assert_unsupported(&path, &["qwen3_vl"]);
        let loader = SafeTensorsLoader::open_qwen3_vl(&path).unwrap();
        assert_eq!(
            loader
                .weights_slice("model.visual.pos_embed.weight")
                .unwrap(),
            &[1, 2, 3, 4]
        );
        assert_eq!(
            loader.weights_slice("model.norm.weight").unwrap(),
            &[4, 3, 2, 1]
        );
        assert_eq!(loader.metadata().hidden_size, 4096);
        drop(loader);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn inspect_rejects_unknown_arch_even_with_language_model_projections() {
        let dir = temp_model_dir("inspect_unknown_vl");
        let path = dir.join("model.safetensors");
        write_named_safetensors(
            &path,
            &[
                ("language_model.layers.0.self_attn.q_proj.weight", &[0; 4]),
                ("language_model.layers.0.mlp.gate_proj.weight", &[0; 4]),
            ],
        );
        let cfg = dir.join("config.json");
        fs::write(&cfg, r#"{"model_type":"qwen3_vl","vision_config":{}}"#).unwrap();
        assert_unsupported(&path, &["qwen3_vl"]);
        let info = inspect_model_headers(&path, 2048).unwrap();
        assert!(!info.supported);
        assert!(info.reasons.iter().any(|r| r.contains("qwen3_vl")));

        fs::write(&cfg, r#"{"model_type":"qwen3"}"#).unwrap();
        assert!(inspect_model_headers(&path, 2048).unwrap().supported);
        fs::remove_dir_all(dir).unwrap();
    }

    fn assert_invalid_config(config: &str, fragments: &[&str]) {
        let dir = temp_model_dir("bad_cfg");
        fs::write(dir.join("config.json"), config).expect("write config");
        let path = write_minimal_safetensors(&dir);
        let err = match open_model_auto(&path) {
            Ok(_) => panic!("expected invalid config error"),
            Err(err) => err,
        };
        assert!(
            matches!(err, LoaderError::InvalidFormat(_)),
            "expected InvalidFormat, got {err:?}"
        );
        let msg = err.to_string();
        for fragment in fragments {
            assert!(msg.contains(fragment), "expected '{fragment}' in '{msg}'");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_qwen35_text_config_parses_gdn_metadata() {
        let dir = temp_model_dir("qwen35_gdn_meta");
        let config = r#"{
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "tie_word_embeddings": false,
            "vision_config": {"depth": 27, "hidden_size": 1152},
            "text_config": {
                "attn_output_gate": true,
                "full_attention_interval": 4,
                "head_dim": 256,
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "layer_types": [
                    "linear_attention", "linear_attention",
                    "linear_attention", "full_attention"
                ],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "model_type": "qwen3_5_text",
                "num_attention_heads": 16,
                "num_hidden_layers": 4,
                "num_key_value_heads": 4,
                "partial_rotary_factor": 0.25,
                "rms_norm_eps": 1e-06,
                "rope_parameters": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "vocab_size": 248320
            }
        }"#;
        fs::write(dir.join("config.json"), config).expect("write config");
        let loader = open_model_auto(write_minimal_safetensors(&dir)).expect("qwen3_5 opens");
        let meta = loader.metadata();
        assert_eq!(meta.model_type, "qwen3_5");
        assert_eq!(meta.layer_count, 4);
        assert_eq!(meta.hidden_size, 4096);
        assert_eq!(meta.vocab_size, 248320);
        assert_eq!(meta.rope_theta, 10_000_000.0);
        assert!((meta.partial_rotary_factor - 0.25).abs() < 1e-6);
        assert_eq!(meta.layer_types.len(), 4);
        assert!(meta.has_linear_attention);
        assert_eq!(
            meta.linear_attention,
            Some(crate::LinearAttentionConfig {
                conv_kernel_dim: 4,
                num_key_heads: 16,
                num_value_heads: 32,
                key_head_dim: 128,
                value_head_dim: 128,
                full_attention_interval: 4,
                attn_output_gate: true,
            })
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_qwen35_language_model_tensor_mapping() {
        let dir = temp_model_dir("qwen35_map");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","num_hidden_layers":4,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"linear_conv_kernel_dim":4,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128}}"#,
        )
        .expect("write config");
        let path = dir.join("model.safetensors");
        write_named_safetensors(
            &path,
            &[
                ("model.language_model.embed_tokens.weight", &[1, 0, 0, 0]),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                    &[2, 0, 0, 0],
                ),
                (
                    "model.language_model.layers.3.self_attn.q_proj.weight",
                    &[3, 0, 0, 0],
                ),
                ("model.language_model.norm.weight", &[4, 0, 0, 0]),
                ("lm_head.weight", &[5, 0, 0, 0]),
                ("model.visual.blocks.0.attn.qkv.weight", &[6, 0, 0, 0]),
                ("mtp.fc.weight", &[7, 0, 0, 0]),
            ],
        );
        let vl = SafeTensorsLoader::open_qwen3_5_vl(&path).unwrap();
        assert_eq!(vl.metadata().model_type, "qwen3_5");
        assert!(vl.metadata().has_linear_attention);
        assert_eq!(
            vl.weights_slice("model.visual.blocks.0.attn.qkv.weight")
                .unwrap(),
            &[6, 0, 0, 0]
        );
        assert!(vl.weights_slice("mtp.fc.weight").is_err());
        assert!(SafeTensorsLoader::open_qwen3_vl(&path).is_err());
        let loader = open_model_auto(&path).expect("qwen3_5 text mapping opens");
        let names: Vec<&str> = loader
            .tensor_entries()
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "lm_head.weight",
                "model.embed_tokens.weight",
                "model.layers.0.linear_attn.in_proj_qkv.weight",
                "model.layers.3.self_attn.q_proj.weight",
                "model.norm.weight",
            ]
        );
        assert_eq!(loader.metadata().tensor_count, 5);
        assert_eq!(
            loader
                .weights_slice("model.embed_tokens.weight")
                .expect("mapped embed"),
            &[1, 0, 0, 0]
        );
        assert_eq!(
            loader
                .weights_slice("model.layers.0.linear_attn.in_proj_qkv.weight")
                .expect("mapped gdn"),
            &[2, 0, 0, 0]
        );
        assert!(matches!(
            loader.weights_slice("model.visual.blocks.0.attn.qkv.weight"),
            Err(LoaderError::TensorNotFound(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_qwen35_sharded_text_only_mapping() {
        let dir = temp_model_dir("qwen35_sharded");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","num_hidden_layers":4,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"linear_conv_kernel_dim":4,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128}}"#,
        )
        .expect("write config");
        write_named_safetensors(
            &dir.join("model-00001-of-00002.safetensors"),
            &[
                ("model.language_model.embed_tokens.weight", &[1, 0, 0, 0]),
                ("model.visual.patch_embed.proj.weight", &[9, 0, 0, 0]),
            ],
        );
        write_named_safetensors(
            &dir.join("model-00002-of-00002.safetensors"),
            &[
                (
                    "model.language_model.layers.3.self_attn.q_proj.weight",
                    &[3, 0, 0, 0],
                ),
                ("mtp.norm.weight", &[8, 0, 0, 0]),
            ],
        );
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{
                "model.language_model.embed_tokens.weight":"model-00001-of-00002.safetensors",
                "model.visual.patch_embed.proj.weight":"model-00001-of-00002.safetensors",
                "model.language_model.layers.3.self_attn.q_proj.weight":"model-00002-of-00002.safetensors",
                "mtp.norm.weight":"model-00002-of-00002.safetensors"
            }}"#,
        )
        .expect("write index");
        let loader = open_model_auto(dir.join("model.safetensors.index.json"))
            .expect("sharded qwen3_5 opens");
        assert_eq!(loader.metadata().tensor_count, 2);
        assert_eq!(
            loader
                .weights_slice("model.embed_tokens.weight")
                .expect("shard1 tensor"),
            &[1, 0, 0, 0]
        );
        assert_eq!(
            loader
                .weights_slice("model.layers.3.self_attn.q_proj.weight")
                .expect("shard2 tensor"),
            &[3, 0, 0, 0]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_reject_malformed_hybrid_gdn_configs() {
        assert_invalid_config(
            r#"{"model_type":"qwen3_5","text_config":{"num_hidden_layers":4,"layer_types":["linear_attention","full_attention"],"linear_conv_kernel_dim":4,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128}}"#,
            &["layer_types has 2 entries", "num_hidden_layers=4"],
        );
        assert_invalid_config(
            r#"{"model_type":"qwen3_5","text_config":{"num_hidden_layers":2,"layer_types":["sliding_attention","full_attention"],"linear_conv_kernel_dim":4,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128}}"#,
            &["unsupported layer type", "sliding_attention"],
        );
        assert_invalid_config(
            r#"{"model_type":"qwen3_5","text_config":{"num_hidden_layers":2,"layer_types":["linear_attention","full_attention"]}}"#,
            &["missing required params", "linear_num_key_heads"],
        );
        assert_invalid_config(
            r#"{"model_type":"qwen3_5","text_config":{"num_hidden_layers":2,"hidden_size":64}}"#,
            &["missing layer_types"],
        );
    }

    #[test]
    fn test_mamba_config_skips_gdn_param_parsing() {
        let dir = temp_model_dir("mamba_regression");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"mamba","architectures":["MambaForCausalLM"],"hidden_size":256,"num_hidden_layers":2}"#,
        )
        .expect("write config");
        let loader = open_model_auto(write_minimal_safetensors(&dir)).expect("mamba loads");
        let meta = loader.metadata();
        assert!(meta.has_linear_attention);
        assert_eq!(meta.linear_attention, None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_qwen4_moe_text_config_metadata() {
        let dir = temp_model_dir("qwen4_moe_meta");
        fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": 2048,
                    "num_hidden_layers": 4,
                    "vocab_size": 248320,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "norm_topk_prob": true,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "hc_count": 4,
                    "hc_lowrank": 256,
                    "ple_layer_ids": [2],
                    "ngram_size": 3,
                    "heads_per_ngram": 8,
                    "split_ngram_parts": 128,
                    "ple_conv_kernel_size": 4,
                    "indexer_budget": 2048,
                    "indexer_compress_ratio": 4,
                    "indexer_n_heads": 4,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 128,
                    "output_gate_type": "sigmoid",
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "linear_conv_kernel_dim": 4,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128
                }
            }"#,
        )
        .expect("write config");
        let loader = open_model_auto(write_minimal_safetensors(&dir)).expect("qwen4_moe loads");
        let meta = loader.metadata();
        assert_eq!(meta.model_type, "qwen4_moe");
        assert_eq!(meta.hc_count, 4);
        assert_eq!(meta.hc_lowrank, 256);
        assert_eq!(meta.shared_expert_intermediate_size, 512);
        assert_eq!(meta.ple_layer_ids, vec![2]);
        assert_eq!(meta.ngram_size, 3);
        assert_eq!(meta.heads_per_ngram, 8);
        assert_eq!(meta.split_ngram_parts, 128);
        assert_eq!(meta.ple_conv_kernel_size, 4);
        assert_eq!(meta.indexer_budget, 2048);
        assert_eq!(meta.indexer_compress_ratio, 4);
        assert_eq!(meta.indexer_n_heads, 4);
        assert_eq!(meta.indexer_kv_heads, 1);
        assert_eq!(meta.indexer_head_dim, 128);
        assert_eq!(meta.output_gate_type.as_deref(), Some("sigmoid"));
        assert!(meta.norm_topk_prob);
        assert!(meta.linear_attention.is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_qwen4_moe_skips_visual_and_mtp() {
        assert_eq!(
            canonical_text_tensor_name(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
            )
            .as_deref(),
            Some("model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
        );
        assert_eq!(
            canonical_text_tensor_name("model.visual.blocks.0.attn.weight"),
            None
        );
        assert_eq!(
            canonical_text_tensor_name("vision_tower.encoder.weight"),
            None
        );
        assert_eq!(
            canonical_text_tensor_name("vision_model.embeddings.weight"),
            None
        );
        assert_eq!(canonical_text_tensor_name("mtp.layers.0.weight"), None);

        // Verify zero-copy PleShardMap lookup across two BF16 PLE shards
        let dir = temp_model_dir("qwen4_ple_shards");
        let shard0_data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8]; // [2, 2] BF16 (4 bytes/row)
        let shard1_data: Vec<u8> = vec![9, 10, 11, 12, 13, 14, 15, 16]; // [2, 2] BF16
        let header = r#"{"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]},"model.visual.patch_embed.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"mtp.norm.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&shard0_data);
        bytes.extend_from_slice(&shard1_data);
        let st_file = dir.join("model.safetensors");
        fs::write(&st_file, bytes).expect("write st");

        let loader = SafeTensorsLoader::open(&st_file).expect("open ple st");
        assert_eq!(loader.metadata().tensor_count, 2);
        assert_eq!(loader.ple_shard_entries(1).map(|s| s.len()), Some(2));
        assert_eq!(loader.ple_shard_row_bf16(1, 0), Some(&[1u8, 2, 3, 4][..]));
        assert_eq!(loader.ple_shard_row_bf16(1, 1), Some(&[5u8, 6, 7, 8][..]));
        assert_eq!(
            loader.ple_shard_row_bf16(1, 2),
            Some(&[9u8, 10, 11, 12][..])
        );
        assert_eq!(
            loader.ple_shard_row_bf16(1, 3),
            Some(&[13u8, 14, 15, 16][..])
        );
        assert_eq!(loader.ple_shard_row_bf16(1, 4), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_qwen4_moe_3d_expert_header_inspect() {
        let dir = temp_model_dir("qwen4_3d_inspect");
        fs::create_dir_all(dir.join("tokenizer-compat")).expect("mkdir compat");
        fs::write(dir.join("tokenizer-compat").join("tokenizer.json"), "{}").expect("tok");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen4_moe","text_config":{"num_hidden_layers":4,"hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"num_experts":256,"num_experts_per_tok":8,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"linear_conv_kernel_dim":4,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128}}"#,
        )
        .expect("write config");
        // 3D fused expert tensor + q_proj (no dense gate_proj.weight)
        let header = r#"{"model.language_model.layers.3.self_attn.q_proj.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]},"model.language_model.layers.3.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[2,4,4],"data_offsets":[32,96]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0u8; 96]);
        let st_file = dir.join("model.safetensors");
        fs::write(&st_file, bytes).expect("write st");

        let info = inspect_model_headers(&st_file, 4096).expect("inspect");
        assert_eq!(info.arch, ModelArch::Qwen4Moe);
        assert!(info.supported, "reasons: {:?}", info.reasons);
        assert!(info.has_tokenizer_json);
        assert!(info.has_fused_gate_up);
        assert!(info.has_moe_tensors);
        assert_eq!(info.num_experts, 256);
        assert_eq!(info.num_experts_per_tok, 8);

        let loader = SafeTensorsLoader::open(&st_file).expect("open 3d");
        assert!(loader.metadata().has_fused_3d_experts);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_qwen4_ple_validation_edge_cases() {
        assert_eq!(
            canonical_text_tensor_name("model.language_model.visual.blocks.0.weight"),
            None
        );
        assert_eq!(canonical_text_tensor_name("model.mtp.norm.weight"), None);
        assert_eq!(
            canonical_text_tensor_name("model.vision_tower.encoder.weight"),
            None
        );
        assert_eq!(
            canonical_text_tensor_name("model.vision_model.embeddings.weight"),
            None
        );

        let write_st = |tag: &str, header: &str, payload: &[u8]| -> (PathBuf, PathBuf) {
            let dir = temp_model_dir(tag);
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(payload);
            let st_file = dir.join("model.safetensors");
            fs::write(&st_file, bytes).expect("write st");
            (dir, st_file)
        };

        // 1. Non-BF16 (F32) PLE shard must fail fast
        let (dir, st) = write_st(
            "qwen4_ple_f32",
            r#"{"model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#,
            &[0u8; 16],
        );
        assert!(matches!(
            SafeTensorsLoader::open(&st),
            Err(LoaderError::InvalidFormat(_))
        ));
        let _ = fs::remove_dir_all(&dir);

        // 2. Unsorted shards (shard_1 before shard_0) with shorter final shard must succeed
        let (dir, st) = write_st(
            "qwen4_ple_unsorted",
            r#"{"model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]},"model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[4,12]}}"#,
            &[9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8],
        );
        let loader = SafeTensorsLoader::open(&st).expect("unsorted ple shards load");
        assert_eq!(loader.ple_shard_row_bf16(1, 0), Some(&[1u8, 2, 3, 4][..]));
        assert_eq!(loader.ple_shard_row_bf16(1, 1), Some(&[5u8, 6, 7, 8][..]));
        assert_eq!(
            loader.ple_shard_row_bf16(1, 2),
            Some(&[9u8, 10, 11, 12][..])
        );
        assert_eq!(loader.ple_shard_row_bf16(1, 3), None);
        let _ = fs::remove_dir_all(&dir);

        // 3. Gap (shard_0 and shard_2) must fail fast
        let (dir, st) = write_st(
            "qwen4_ple_gap",
            r#"{"model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"model.layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]}}"#,
            &[0u8; 16],
        );
        assert!(matches!(
            SafeTensorsLoader::open(&st),
            Err(LoaderError::InvalidFormat(_))
        ));
        let _ = fs::remove_dir_all(&dir);

        // 4. Duplicate index via leading zero (shard_0 and shard_00) must fail fast
        let (dir, st) = write_st(
            "qwen4_ple_dup",
            r#"{"model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"model.layers.1.ple.ple_embedding.ngram_embedding.shard_00.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]}}"#,
            &[0u8; 16],
        );
        assert!(matches!(
            SafeTensorsLoader::open(&st),
            Err(LoaderError::InvalidFormat(_))
        ));
        let _ = fs::remove_dir_all(&dir);

        // 5. Mismatched dim across shards must fail fast
        let (dir, st) = write_st(
            "qwen4_ple_dim",
            r#"{"model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[8,20]}}"#,
            &[0u8; 20],
        );
        assert!(matches!(
            SafeTensorsLoader::open(&st),
            Err(LoaderError::InvalidFormat(_))
        ));
        let _ = fs::remove_dir_all(&dir);

        // 6. Non-uniform rows on a non-final shard must fail fast
        let (dir, st) = write_st(
            "qwen4_ple_rows",
            r#"{"model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[8,12]},"model.layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[12,16]}}"#,
            &[0u8; 16],
        );
        assert!(matches!(
            SafeTensorsLoader::open(&st),
            Err(LoaderError::InvalidFormat(_))
        ));
        let _ = fs::remove_dir_all(&dir);

        // 7. qwen4_moe missing layer_types must fail fast
        let dir = temp_model_dir("qwen4_missing_layer_types");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen4_moe","text_config":{"num_hidden_layers":4,"hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256}}"#,
        )
        .expect("write config");
        let st_file = write_minimal_safetensors(&dir);
        assert!(matches!(
            SafeTensorsLoader::open(&st_file),
            Err(LoaderError::InvalidFormat(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
