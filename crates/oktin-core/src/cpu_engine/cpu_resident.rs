use super::*;

/// Full CPU-resident decoder: embedding, all layers and LM head live in RAM.
pub struct CpuResidentEngine {
    pub cfg: CpuModelConfig,
    embed: HostWeight,
    final_norm: Vec<f32>,
    lm_head: Option<HostWeight>,
    score_head: Option<HostWeight>,
    pub layers: Vec<CpuLayer>,
    rope: Rope,
    cached_tokens: Vec<u32>,
    logits_scratch: Vec<f32>,
    decode_scratch: CpuDecodeScratch,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub sampling: SamplingConfig,
    prefill_chunk: usize,
    yield_ms: u64,
    rng_state: u64,
    pub moe_cache: crate::moe_cache::MoeExpertCache,
    pub use_turbo_kv: bool,
    pub is_native_ternary: bool,
    pub cold_stream_plan: Option<crate::flash_stream::NeuronBundlePlan>,
}

impl CpuResidentEngine {
    /// Loads every tensor into RAM (`Q4_G64` when `use_q4`, otherwise BF16).
    pub fn load(
        loader: &dyn ModelFormatLoader,
        max_seq: usize,
        use_q4: bool,
    ) -> Result<Self, String> {
        let policy = if use_q4 {
            CpuQuantPolicy::Fixed(QuantTier::Q4G64)
        } else {
            CpuQuantPolicy::Bf16
        };
        Self::load_with_policy(loader, max_seq, policy)
    }

    /// Loads every tensor into RAM using a full [`CpuQuantPolicy`] (`Q2_I64`–`Q8_G64`, `auto`, `bf16`).
    pub fn load_with_policy(
        loader: &dyn ModelFormatLoader,
        max_seq: usize,
        policy: CpuQuantPolicy,
    ) -> Result<Self, String> {
        let cfg = CpuModelConfig::from_loader(loader, max_seq)?;
        let entries = loader.tensor_entries();
        let n_layers = loader.metadata().layer_count as usize;
        let is_moe = entries.iter().any(|e| {
            e.name.contains("experts.")
                || e.name.contains("block_sparse_moe")
                || e.name.contains(".mlp.gate.")
        });
        let is_native_ternary = loader
            .metadata()
            .quantization_method
            .as_deref()
            .is_some_and(crate::bitnet_158::is_native_ternary_arch);
        let total_model_bytes: usize = entries
            .iter()
            .map(|e| loader.weights_slice(&e.name).map(|b| b.len()).unwrap_or(0))
            .sum();
        let hw = oktin_hw::HardwareProfile::detect();
        let hot_ram_budget = (hw.budget.hot_ram_budget_mb as usize).saturating_mul(1024 * 1024);
        let cold_stream_plan = if hot_ram_budget > 0 && total_model_bytes > hot_ram_budget {
            let profile = oktin_hw::profile::OktinDeviceProfile::detect(
                oktin_hw::governor::GovernorMode::Auto,
                None,
            );
            let (plan, warn) = crate::flash_stream::plan_neuron_bundle_read(
                profile.storage_class,
                profile.page_size,
                profile.fs_sector_size,
                0,
                total_model_bytes.min(512 * 1024),
                None,
            );
            if let Some(msg) = warn {
                oktin_protocol::oktin_log!(
                    oktin_protocol::LogLevel::Warn,
                    "oktin-core",
                    "flash_stream_fallback",
                    "{msg}"
                );
            }
            Some(plan)
        } else {
            None
        };
        let find = |cands: &[&str]| -> Result<String, String> {
            cands
                .iter()
                .find(|c| entries.iter().any(|e| e.name == **c))
                .map(|c| c.to_string())
                .ok_or_else(|| format!("missing tensor: {}", cands.join(", ")))
        };
        let matrix = |name: &str, out_dim: usize, in_dim: usize| -> Result<HostWeight, String> {
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let bytes = loader
                .weights_slice(name)
                .map_err(|err| format!("read {name}: {err}"))?;
            let bf16 = to_bf16_bytes(name, e.dtype, bytes)?;
            let tier = policy.resolve_tensor(name, n_layers);
            let w = HostWeight::from_bf16_with_tier(&bf16, out_dim, in_dim, tier);
            let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
            Ok(w)
        };

        let embed_name = find(&["model.embed_tokens.weight", "embed_tokens.weight"])?;
        let embed = matrix(&embed_name, cfg.vocab, cfg.hidden)?;
        let norm_name = find(&["model.norm.weight", "norm.weight"])?;
        let norm_entry = entries
            .iter()
            .find(|e| e.name == norm_name)
            .ok_or_else(|| format!("missing tensor: {norm_name}"))?;
        let mut final_norm = decode_tensor_to_f32(
            &norm_name,
            norm_entry.dtype,
            loader
                .weights_slice(&norm_name)
                .map_err(|e| format!("read {norm_name}: {e}"))?,
        )?;
        if cfg.rmsnorm_unit_offset {
            for x in &mut final_norm {
                *x += 1.0;
            }
        }
        let lm_head = if entries.iter().any(|e| e.name == "lm_head.weight") {
            Some(matrix("lm_head.weight", cfg.vocab, cfg.hidden)?)
        } else {
            None
        };
        let score_head = [
            "score.weight",
            "classifier.weight",
            "classifier.out_proj.weight",
        ]
        .iter()
        .find_map(|cand| {
            let entry = entries.iter().find(|e| e.name == *cand)?;
            if entry.shape.len() == 2 && entry.shape[1] == cfg.hidden {
                matrix(cand, entry.shape[0], entry.shape[1]).ok()
            } else {
                None
            }
        });
        let layers = (0..n_layers)
            .map(|l| {
                oktin_hw::check_load_headroom(l, n_layers)?;
                CpuLayer::load_with_policy(loader, l, n_layers, policy)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let rope = Rope::new_partial(cfg.head_dim, cfg.rotary_dim, cfg.rope_theta);
        Ok(Self {
            cfg,
            embed,
            final_norm,
            lm_head,
            score_head,
            layers,
            rope,
            cached_tokens: Vec::new(),
            logits_scratch: Vec::new(),
            decode_scratch: CpuDecodeScratch::default(),
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
            repetition_window: DEFAULT_REPETITION_WINDOW,
            sampling: SamplingConfig::default(),
            prefill_chunk: PREFILL_CHUNK,
            yield_ms: 0,
            rng_state: 42,
            moe_cache: crate::moe_cache::MoeExpertCache::new(is_moe, 8),
            use_turbo_kv: false,
            is_native_ternary,
            cold_stream_plan,
        })
    }

    /// Enables or disables opt-in `Fast-TurboQuant` FWHT KV rotation over `k8v4`.
    pub fn set_turbo_kv(&mut self, enabled: bool) {
        self.use_turbo_kv = enabled;
    }

    /// Compresses a single KV head vector using deterministic per-layer FWHT + Rademacher rotation.
    pub fn turbo_kv_quantize_head(layer_idx: usize, head: &[f32]) -> (Vec<i8>, f32, u64) {
        let seed = 0x517c_c1b7_2722_0a95u64 ^ (layer_idx as u64);
        let rotated = crate::kv_turbo::turbo_rotate(head, seed);
        let (q, scale) = crate::kv_turbo::quantize_rotated_i8(&rotated);
        (q, scale, seed)
    }

    /// Plans a contiguous flash/SSD layer read with explicit `EPERM`/`EINVAL` fallback support.
    pub fn plan_cold_layer_stream(
        storage: oktin_hw::profile::StorageClass,
        page_size: usize,
        sector_size: usize,
        offset: usize,
        payload_bytes: usize,
        simulated_direct_err: Option<&str>,
    ) -> (crate::flash_stream::NeuronBundlePlan, Option<String>) {
        crate::flash_stream::plan_neuron_bundle_read(
            storage,
            page_size,
            sector_size,
            offset,
            payload_bytes,
            simulated_direct_err,
        )
    }

    /// Executes a native BitNet b1.58 ternary matvec strictly gated by checkpoint metadata.
    pub fn run_ternary_matvec_checked(
        arch_name: &str,
        packed: &[u8],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
        scale: f32,
    ) -> Result<Vec<f32>, crate::bitnet_158::BitNetError> {
        crate::bitnet_158::matvec_ternary_checked(arch_name, packed, x, out_dim, in_dim, scale)
    }

    pub fn set_governor_hints(&mut self, prefill_chunk: usize, yield_ms: u64) {
        self.prefill_chunk = if prefill_chunk == 0 {
            PREFILL_CHUNK
        } else {
            prefill_chunk.clamp(8, 256)
        };
        self.yield_ms = yield_ms.min(10);
    }

    pub fn weights_bytes(&self) -> usize {
        self.embed.memory_bytes()
            + self.lm_head.as_ref().map_or(0, |w| w.memory_bytes())
            + self.score_head.as_ref().map_or(0, |w| w.memory_bytes())
            + self.layers.iter().map(|l| l.weights_bytes()).sum::<usize>()
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.kv_cache_bytes())
            .sum::<usize>()
    }

    pub fn scratch_bytes(&self) -> usize {
        self.decode_scratch.memory_bytes() + self.logits_scratch.capacity() * 4
    }

    pub fn memory_bytes(&self) -> usize {
        self.weights_bytes() + self.kv_cache_bytes()
    }

    pub fn clear_kv(&mut self) {
        oktin_protocol::zeroize_u32(&mut self.cached_tokens);
        self.cached_tokens.clear();
        for l in &mut self.layers {
            l.clear();
        }
        self.decode_scratch.zeroize_and_clear();
        oktin_protocol::zeroize_f32(&mut self.logits_scratch);
        self.logits_scratch.clear();
    }

    pub fn set_sampling(&mut self, cfg: SamplingConfig) {
        self.sampling = cfg;
        self.repetition_penalty = cfg.repeat_penalty;
        self.rng_state = cfg.seed;
    }

    /// Runs a full forward pass over `tokens` skipping `lm_head` and returns normalized final
    /// hidden states `[tokens.len() * cfg.hidden]`. Clears KV cache first so calls are stateless.
    pub fn forward_hidden_all(&mut self, tokens: &[u32]) -> Vec<f32> {
        if tokens.is_empty() {
            return Vec::new();
        }
        self.clear_kv();
        let h = self.cfg.hidden;
        let embed_scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        let mut hidden = Vec::with_capacity(tokens.len() * h);
        for &tok in tokens {
            let row = self.embed.row_f32(tok as usize % self.cfg.vocab);
            if embed_scale != 1.0 {
                hidden.extend(row.into_iter().map(|v| v * embed_scale));
            } else {
                hidden.extend(row);
            }
        }
        forward_layers_with_scratch(
            &mut self.layers,
            &mut hidden,
            0,
            &self.cfg,
            &self.rope,
            &mut self.decode_scratch,
        );
        for row in hidden.chunks_exact_mut(h) {
            rmsnorm_inplace(row, &self.final_norm, self.cfg.rms_eps);
        }
        hidden
    }

    /// Computes a dense pooled embedding vector for `tokens`.
    pub fn embed(
        &mut self,
        tokens: &[u32],
        pooling: oktin_protocol::PoolingMode,
        normalize: bool,
    ) -> Vec<f32> {
        if tokens.is_empty() {
            return vec![0.0f32; self.cfg.hidden];
        }
        let mut hidden = self.forward_hidden_all(tokens);
        let pooled = oktin_backend::math::pool_hidden_states(
            &hidden,
            tokens.len(),
            self.cfg.hidden,
            pooling,
            normalize,
        );
        oktin_protocol::zeroize_f32(&mut hidden);
        pooled
    }

    /// Computes sequence classification / reward / reranker logits using `score_head`
    /// (`score.weight` / `classifier.weight`).
    pub fn classify_or_score(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let (out_dim, need_prep) = match self.score_head.as_ref() {
            Some(head) => (head.out_dim(), head.needs_q4_prep()),
            None => {
                return Err("model has no score.weight or classifier.weight head".to_string());
            }
        };
        let mut hidden = self.forward_hidden_all(tokens);
        let h = self.cfg.hidden;
        if hidden.len() < h {
            return Err("empty token sequence for scoring".to_string());
        }
        let last = hidden[hidden.len() - h..].to_vec();
        oktin_protocol::zeroize_f32(&mut hidden);
        let inp = [PreparedInput::new_for(last, need_prep)];
        let mut scores = vec![0.0f32; out_dim];
        let head = self
            .score_head
            .as_ref()
            .ok_or_else(|| "score head missing".to_string())?;
        head.matmul(&inp, &mut scores);
        Ok(scores)
    }

    /// Returns whether this loaded model carries a linear scoring/classification head.
    pub fn has_score_head(&self) -> bool {
        self.score_head.is_some()
    }

    /// Feeds `tokens` at `start_pos..` and returns raw logits for the final token.
    pub fn forward_logits(&mut self, tokens: &[u32], start_pos: usize) -> Vec<f32> {
        if tokens.is_empty() {
            return vec![0.0f32; self.cfg.vocab];
        }
        let h = self.cfg.hidden;
        let embed_scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        let mut hidden = Vec::with_capacity(tokens.len() * h);
        for &tok in tokens {
            let row = self.embed.row_f32(tok as usize % self.cfg.vocab);
            if embed_scale != 1.0 {
                hidden.extend(row.into_iter().map(|v| v * embed_scale));
            } else {
                hidden.extend(row);
            }
        }
        forward_layers_with_scratch(
            &mut self.layers,
            &mut hidden,
            start_pos,
            &self.cfg,
            &self.rope,
            &mut self.decode_scratch,
        );
        let last = &hidden[(tokens.len() - 1) * h..];
        let lm_w = self.lm_head.as_ref().unwrap_or(&self.embed);
        let normed = [PreparedInput::new_for(
            rmsnorm(last, &self.final_norm, self.cfg.rms_eps),
            lm_w.needs_q4_prep(),
        )];
        let mut logits = vec![0.0f32; self.cfg.vocab];
        lm_w.matmul(&normed, &mut logits);
        if let Some(cap) = self.cfg.final_logit_softcapping
            && cap > 0.0
        {
            for l in &mut logits {
                *l = softcap(*l, cap);
            }
        }
        logits
    }

    /// Feeds `tokens` at positions `start_pos..` and optionally computes next token logits.
    fn forward_tokens(&mut self, tokens: &[u32], start_pos: usize, compute_logits: bool) -> u32 {
        if tokens.is_empty() {
            return 0;
        }
        let h = self.cfg.hidden;
        let embed_scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        let mut hidden = std::mem::take(&mut self.decode_scratch.hidden_buf);
        hidden.clear();
        hidden.reserve(tokens.len() * h);
        if tokens.len() == 1 {
            self.embed
                .row_f32_into(tokens[0] as usize % self.cfg.vocab, &mut hidden);
            if embed_scale != 1.0 {
                for v in &mut hidden {
                    *v *= embed_scale;
                }
            }
        } else {
            let mut row_tmp = Vec::with_capacity(h);
            for &tok in tokens {
                self.embed
                    .row_f32_into(tok as usize % self.cfg.vocab, &mut row_tmp);
                if embed_scale != 1.0 {
                    hidden.extend(row_tmp.iter().map(|&v| v * embed_scale));
                } else {
                    hidden.extend_from_slice(&row_tmp);
                }
            }
        }
        forward_layers_with_scratch(
            &mut self.layers,
            &mut hidden,
            start_pos,
            &self.cfg,
            &self.rope,
            &mut self.decode_scratch,
        );
        if !compute_logits {
            self.decode_scratch.hidden_buf = hidden;
            return 0;
        }

        let last = &hidden[(tokens.len() - 1) * h..];
        let lm_w = self.lm_head.as_ref().unwrap_or(&self.embed);
        rmsnorm_into(
            last,
            &self.final_norm,
            self.cfg.rms_eps,
            &mut self.decode_scratch.normed_buf,
        );
        let normed_ref = self
            .decode_scratch
            .prep
            .prepare(&self.decode_scratch.normed_buf, lm_w.needs_q4_prep());
        if self.logits_scratch.len() != self.cfg.vocab {
            self.logits_scratch.resize(self.cfg.vocab, 0.0);
        }
        lm_w.matmul_single(normed_ref, &mut self.logits_scratch);
        self.decode_scratch.hidden_buf = hidden;
        if let Some(cap) = self.cfg.final_logit_softcapping
            && cap > 0.0
        {
            for l in &mut self.logits_scratch {
                *l = softcap(*l, cap);
            }
        }
        if self.repetition_penalty > 1.0 {
            let win = self.repetition_window;
            let start = self.cached_tokens.len().saturating_sub(win);
            apply_repetition_penalty_with_scratch(
                &mut self.logits_scratch,
                &self.cached_tokens[start..],
                self.repetition_penalty,
                &mut self.decode_scratch.seen_buf,
            );
        }
        sample_logits(&self.logits_scratch, &self.sampling, &mut self.rng_state)
    }

    /// Runs a single batched forward pass over `tokens` starting at `start_pos`, leaving KV caches
    /// populated for `start_pos..start_pos + tokens.len()`, and returns the target model's exact
    /// greedy next token for every row `0..tokens.len()`.
    ///
    /// Mirrors `ResidentCudaEngine::verify_tokens_batch_gpu`: projects all `m` hidden rows through
    /// `rmsnorm` + `lm_head`, applying `final_logit_softcapping` before `apply_repetition_penalty`
    /// on each sequential window (`[cached_tokens..., tokens[..=i]]`).
    pub fn verify_tokens_batch_cpu(&mut self, tokens: &[u32], start_pos: usize) -> Vec<u32> {
        let m = tokens.len().min(self.cfg.max_seq.saturating_sub(start_pos));
        if m == 0 {
            return Vec::new();
        }
        let tokens = &tokens[..m];
        let h = self.cfg.hidden;
        let embed_scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        let mut hidden = std::mem::take(&mut self.decode_scratch.hidden_buf);
        hidden.clear();
        hidden.reserve(m * h);
        let mut row_tmp = Vec::with_capacity(h);
        for &tok in tokens {
            self.embed
                .row_f32_into(tok as usize % self.cfg.vocab, &mut row_tmp);
            if embed_scale != 1.0 {
                hidden.extend(row_tmp.iter().map(|&v| v * embed_scale));
            } else {
                hidden.extend_from_slice(&row_tmp);
            }
        }
        forward_layers_with_scratch(
            &mut self.layers,
            &mut hidden,
            start_pos,
            &self.cfg,
            &self.rope,
            &mut self.decode_scratch,
        );

        let lm_w = self.lm_head.as_ref().unwrap_or(&self.embed);
        let need_lm_prep = lm_w.needs_q4_prep();
        if self.logits_scratch.len() != self.cfg.vocab {
            self.logits_scratch.resize(self.cfg.vocab, 0.0);
        }
        let cap = self.cfg.final_logit_softcapping.unwrap_or(0.0);
        let rep = self.repetition_penalty;
        let win = self.repetition_window;
        let mut preds = Vec::with_capacity(m);
        let mut seq_hist = Vec::with_capacity(win);

        for (i, row) in hidden.chunks_exact(h).take(m).enumerate() {
            rmsnorm_into(
                row,
                &self.final_norm,
                self.cfg.rms_eps,
                &mut self.decode_scratch.normed_buf,
            );
            let normed_ref = self
                .decode_scratch
                .prep
                .prepare(&self.decode_scratch.normed_buf, need_lm_prep);
            lm_w.matmul_single(normed_ref, &mut self.logits_scratch);
            if cap > 0.0 {
                for l in &mut self.logits_scratch {
                    *l = softcap(*l, cap);
                }
            }
            if rep > 1.0 && win > 0 {
                seq_hist.clear();
                let added = i + 1;
                if added < win {
                    let from_cache = (win - added).min(self.cached_tokens.len());
                    let c_start = self.cached_tokens.len() - from_cache;
                    seq_hist.extend_from_slice(&self.cached_tokens[c_start..]);
                    seq_hist.extend_from_slice(&tokens[..added]);
                } else {
                    seq_hist.extend_from_slice(&tokens[added - win..added]);
                }
                apply_repetition_penalty_with_scratch(
                    &mut self.logits_scratch,
                    &seq_hist,
                    rep,
                    &mut self.decode_scratch.seen_buf,
                );
            }
            preds.push(oktin_backend::math::argmax_f32(&self.logits_scratch));
        }
        self.decode_scratch.hidden_buf = hidden;
        preds
    }

    /// Streams tokens using opt-in suffix n-gram self-speculation (greedy-only; falls back to
    /// [`Self::generate_stream`] whenever `temperature > 0.0`).
    /// Guarantees exact autoregressive greedy target parity.
    pub fn generate_ngram_speculative_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        draft_k: usize,
        mut on_token: F,
    ) -> (usize, usize, usize, oktin_protocol::SpeculativeStats)
    where
        F: FnMut(u32) -> bool,
    {
        if self.sampling.temperature > 0.0 {
            let (c, p, g) =
                self.generate_stream(prompt_tokens, max_new_tokens, eos_token_id, on_token);
            return (c, p, g, oktin_protocol::SpeculativeStats::default());
        }
        if prompt_tokens.is_empty() {
            return (0, 0, 0, oktin_protocol::SpeculativeStats::default());
        }
        let max_seq = self.cfg.max_seq;
        let sink_buf: Vec<u32>;
        let prompt: &[u32] = if prompt_tokens.len() >= max_seq {
            self.clear_kv();
            let keep_recent = max_seq.saturating_sub(128).max(16);
            let mut sink = crate::kv_sink::StreamingKvSink::new(4, keep_recent);
            for (idx, &tok) in prompt_tokens.iter().enumerate() {
                sink.push(tok, idx < 4);
            }
            sink_buf = sink
                .ordered_rope_positions()
                .into_iter()
                .map(|(slot, _)| slot.token_id)
                .collect();
            &sink_buf
        } else {
            prompt_tokens
        };

        let matched = self
            .cached_tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let common = matched.min(prompt.len() - 1);
        self.cached_tokens.truncate(common);
        let kvd = self.cfg.kv_dim;
        for l in &mut self.layers {
            l.truncate(common, kvd);
        }

        let new_prefill = prompt.len() - common;
        let chunk_sz = self.prefill_chunk.max(1);
        let mut prev_tok = 0u32;
        let mut pos = common;
        while pos < prompt.len() {
            let end = (pos + chunk_sz).min(prompt.len());
            let is_last = end == prompt.len();
            self.cached_tokens.extend_from_slice(&prompt[pos..end]);
            prev_tok = self.forward_tokens(&prompt[pos..end], pos, is_last);
            pos = end;
            if !is_last && self.yield_ms > 0 {
                if self.yield_ms == 1 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(self.yield_ms));
                }
            }
        }

        let mut stats = oktin_protocol::SpeculativeStats::default();
        let mut emitted = 0usize;
        if max_new_tokens == 0 || prompt.len() >= max_seq || eos_token_id == Some(prev_tok) {
            return (common, new_prefill, emitted, stats);
        }
        emitted += 1;
        if !on_token(prev_tok) {
            return (common, new_prefill, emitted, stats);
        }

        let k = draft_k.clamp(1, 8);
        let mut ema = oktin_protocol::NgramEma::default();
        let mut draft_tokens = Vec::with_capacity(k);
        let mut verify_input = Vec::with_capacity(k + 1);
        let mut hist = Vec::with_capacity(self.cached_tokens.len() + max_new_tokens);
        hist.extend_from_slice(&self.cached_tokens);
        hist.push(prev_tok);

        while emitted < max_new_tokens {
            let cur_len = self.cached_tokens.len();
            if cur_len + 1 >= max_seq {
                break;
            }
            let room = (max_new_tokens - emitted).min(max_seq - cur_len - 1);
            let round_k = k.min(room);
            draft_tokens.clear();
            if round_k > 0 && ema.should_draft() {
                oktin_protocol::propose_ngram_draft(&hist, 5, 2, round_k, &mut draft_tokens);
            }
            if draft_tokens.is_empty() {
                self.cached_tokens.push(prev_tok);
                let next_tok = self.forward_tokens(&[prev_tok], cur_len, true);
                if eos_token_id == Some(next_tok) {
                    break;
                }
                emitted += 1;
                if !on_token(next_tok) {
                    break;
                }
                hist.push(next_tok);
                prev_tok = next_tok;
                continue;
            }

            verify_input.clear();
            verify_input.push(prev_tok);
            verify_input.extend_from_slice(&draft_tokens);
            let preds = self.verify_tokens_batch_cpu(&verify_input, cur_len);
            stats.rounds += 1;
            stats.proposed += draft_tokens.len();

            let mut accepted = 0usize;
            let mut stop = false;
            for (i, &d_tok) in draft_tokens.iter().enumerate() {
                let t_tok = preds[i];
                if eos_token_id == Some(t_tok) {
                    stop = true;
                    break;
                }
                emitted += 1;
                stats.emitted += 1;
                if !on_token(t_tok) {
                    stop = true;
                    break;
                }
                hist.push(t_tok);
                if t_tok == d_tok {
                    accepted += 1;
                    stats.accepted += 1;
                } else {
                    prev_tok = t_tok;
                    break;
                }
                if emitted >= max_new_tokens {
                    stop = true;
                    break;
                }
            }
            if !stop && accepted == draft_tokens.len() && cur_len + accepted + 1 < max_seq {
                let bonus = preds[draft_tokens.len()];
                if eos_token_id == Some(bonus) {
                    stop = true;
                } else {
                    emitted += 1;
                    stats.emitted += 1;
                    if !on_token(bonus) {
                        stop = true;
                    }
                    hist.push(bonus);
                    prev_tok = bonus;
                }
            }

            let committed_end = cur_len + accepted + 1;
            for &t in &verify_input[..accepted + 1] {
                self.cached_tokens.push(t);
            }
            for l in &mut self.layers {
                l.truncate(committed_end, kvd);
            }
            ema.record(accepted, draft_tokens.len());
            if stop {
                break;
            }
        }
        oktin_protocol::zeroize_u32(&mut hist);
        oktin_protocol::zeroize_u32(&mut draft_tokens);
        oktin_protocol::zeroize_u32(&mut verify_input);
        (common, new_prefill, emitted, stats)
    }

    /// Streams greedy tokens with longest-common-prefix KV reuse.
    /// Returns `(reused_prefix_tokens, new_prefill_tokens, generated_tokens)`.
    pub fn generate_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        mut on_token: F,
    ) -> (usize, usize, usize)
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return (0, 0, 0);
        }
        let max_seq = self.cfg.max_seq;
        let sink_buf: Vec<u32>;
        let prompt: &[u32] = if prompt_tokens.len() >= max_seq {
            self.clear_kv();
            let keep_recent = max_seq.saturating_sub(128).max(16);
            let mut sink = crate::kv_sink::StreamingKvSink::new(4, keep_recent);
            for (idx, &tok) in prompt_tokens.iter().enumerate() {
                sink.push(tok, idx < 4);
            }
            sink_buf = sink
                .ordered_rope_positions()
                .into_iter()
                .map(|(slot, _)| slot.token_id)
                .collect();
            &sink_buf
        } else {
            prompt_tokens
        };

        let matched = self
            .cached_tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let common = matched.min(prompt.len() - 1);
        self.cached_tokens.truncate(common);
        let kvd = self.cfg.kv_dim;
        for l in &mut self.layers {
            l.truncate(common, kvd);
        }

        let new_prefill = prompt.len() - common;
        let chunk_sz = self.prefill_chunk.max(1);
        let mut next = 0u32;
        let mut pos = common;
        while pos < prompt.len() {
            let end = (pos + chunk_sz).min(prompt.len());
            let is_last_chunk = end == prompt.len();
            self.cached_tokens.extend_from_slice(&prompt[pos..end]);
            next = self.forward_tokens(&prompt[pos..end], pos, is_last_chunk);
            pos = end;
            if !is_last_chunk && self.yield_ms > 0 {
                if self.yield_ms == 1 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(self.yield_ms));
                }
            }
        }

        let mut generated = 0usize;
        for step in 0..max_new_tokens {
            let cur = prompt.len() + step;
            if cur >= max_seq || eos_token_id == Some(next) {
                break;
            }
            generated += 1;
            if !on_token(next) {
                break;
            }
            if step + 1 < max_new_tokens && cur + 1 < max_seq {
                self.cached_tokens.push(next);
                next = self.forward_tokens(&[next], cur, true);
            }
        }
        (common, new_prefill, generated)
    }
}

impl oktin_backend::ComputeBackend for CpuResidentEngine {
    fn backend_name(&self) -> &'static str {
        "cpu"
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        if tokens.is_empty() {
            return Err(oktin_protocol::EngineError::new(
                "empty_prompt",
                "prefill requires at least 1 token",
            ));
        }
        self.clear_kv();
        Ok(self.forward_logits(tokens, 0))
    }

    fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        Ok(self.forward_logits(&[token_id], pos))
    }

    fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, oktin_protocol::EngineError> {
        if seq_len > self.cfg.max_seq {
            return Err(oktin_protocol::EngineError::new(
                "kv_overflow",
                format!(
                    "requested seq_len {seq_len} exceeds max_seq {}",
                    self.cfg.max_seq
                ),
            ));
        }
        let kv_dim = self.cfg.kv_dim;
        // 2 tensors (K + V) * 2 bytes/element (BF16) = 4 bytes per element per token.
        Ok(self.layers.len() * seq_len * kv_dim * 4)
    }

    fn trim(&mut self) -> usize {
        let before = self.memory_bytes();
        self.cached_tokens.clear();
        for l in &mut self.layers {
            l.clear_and_shrink();
        }
        before.saturating_sub(self.memory_bytes())
    }

    fn stats(&self) -> oktin_backend::BackendStats {
        oktin_backend::BackendStats {
            active_kv_bytes: (self.layers.len() * self.cached_tokens.len() * self.cfg.kv_dim * 4)
                as u64,
            weights_bytes: self.memory_bytes() as u64,
            gpu_layers: 0,
            cpu_layers: self.layers.len(),
        }
    }

    fn supported_capabilities(&self) -> &'static [oktin_protocol::ModelCapability] {
        &[
            oktin_protocol::ModelCapability::TextGeneration,
            oktin_protocol::ModelCapability::Embedding,
            oktin_protocol::ModelCapability::Rerank,
            oktin_protocol::ModelCapability::Classification,
            oktin_protocol::ModelCapability::HybridLinear,
        ]
    }

    fn forward_hidden(
        &mut self,
        tokens: &[u32],
        _causal: bool,
    ) -> Result<(Vec<f32>, usize, usize), oktin_protocol::EngineError> {
        if tokens.is_empty() {
            return Err(oktin_protocol::EngineError::new(
                "empty_prompt",
                "forward_hidden requires at least 1 token",
            ));
        }
        let hidden = self.forward_hidden_all(tokens);
        Ok((hidden, tokens.len(), self.cfg.hidden))
    }

    fn score_sequence(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        self.classify_or_score(tokens)
            .map_err(|e| oktin_protocol::EngineError::new("score_error", e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_matrix(out_dim: usize, in_dim: usize) -> Vec<u8> {
        let mut raw = Vec::with_capacity(out_dim * in_dim * 2);
        for r in 0..out_dim {
            for c in 0..in_dim {
                let val = (((r * 31 + c * 17) % 100) as f32 - 50.0) * 0.02;
                raw.extend_from_slice(&((val.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        raw
    }

    #[test]
    fn simd_q4_matches_scalar_and_batched_matches_single() {
        let (od, id) = (96, 256);
        let raw = bf16_matrix(od, id);
        let w = HostWeight::from_bf16(&raw, od, id, true);
        let xs: Vec<PreparedInput> = (0..3)
            .map(|t| {
                PreparedInput::new((0..id).map(|i| ((i + t * 7) as f32 * 0.03).sin()).collect())
            })
            .collect();

        let mut batched = vec![0.0f32; 3 * od];
        w.matmul(&xs, &mut batched);
        let HostWeight::Q4(m) = &w else {
            panic!("expected Q4 weight")
        };
        for (t, x) in xs.iter().enumerate() {
            let mut single = vec![0.0f32; od];
            w.matmul(std::slice::from_ref(x), &mut single);
            for r in 0..od {
                let scalar = dot_q4_g64_row(
                    &m.packed[r * id / 2..(r + 1) * id / 2],
                    &m.scales[r * id / 64..(r + 1) * id / 64],
                    &x.x,
                );
                assert!(
                    (single[r] - scalar).abs() < 1e-1,
                    "simd vs scalar row {r}: single={} scalar={}",
                    single[r],
                    scalar
                );
                assert!(
                    (batched[t * od + r] - single[r]).abs() < 1e-4,
                    "batched row {r}"
                );
            }
        }
    }

    #[test]
    fn q4_row_dequant_matches_dot() {
        let (od, id) = (4, 128);
        let w = HostWeight::from_bf16(&bf16_matrix(od, id), od, id, true);
        let x = PreparedInput::new((0..id).map(|i| (i as f32 * 0.05).cos()).collect());
        for r in 0..od {
            let row = w.row_f32(r);
            let expect: f32 = row.iter().zip(&x.x).map(|(a, b)| a * b).sum();
            let got = w.dot_row(r, x.as_ref());
            assert!(
                (got - expect).abs() < 5e-2,
                "row {r}: got={got} expect={expect}"
            );
        }
    }

    #[test]
    fn repetition_penalty_matches_cuda_semantics() {
        let mut logits = vec![2.0, -2.0, 1.0];
        let mut seen = Vec::new();
        apply_repetition_penalty_with_scratch(&mut logits, &[0, 1, 0], 2.0, &mut seen);
        assert_eq!(logits, vec![1.0, -4.0, 1.0]);
    }

    #[test]
    fn sampling_greedy_and_stochastic_work() {
        let logits = vec![0.1, 5.0, 4.8, -1.0];
        let mut rng = 12345u64;
        assert_eq!(
            sample_logits(&logits, &SamplingConfig::default(), &mut rng),
            1
        );

        let stochastic = SamplingConfig {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 2,
            repeat_penalty: 1.1,
            seed: 99,
            max_tokens: 512,
        };
        let mut rng2 = stochastic.seed;
        for _ in 0..16 {
            let tok = sample_logits(&logits, &stochastic, &mut rng2);
            assert!(
                tok == 1 || tok == 2,
                "top_k=2 must pick from top 2: got {tok}"
            );
        }

        // top_k == 0 disables top-k truncation (must not cap at 64).
        let mut wide = vec![-100.0f32; 128];
        wide[120] = 10.0;
        let no_topk = SamplingConfig {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 0,
            ..Default::default()
        };
        assert_eq!(sample_logits(&wide, &no_topk, &mut rng2), 120);

        // NaN logits must be ignored rather than winning argmax/sampling.
        let with_nan = vec![f32::NAN, 1.0, 5.0, f32::NEG_INFINITY];
        assert_eq!(
            sample_logits(&with_nan, &SamplingConfig::default(), &mut rng2),
            2
        );
        assert_eq!(sample_logits(&with_nan, &no_topk, &mut rng2), 2);
    }

    #[test]
    fn test_t07_engine_wiring_helpers() {
        // U1: Fast-TurboQuant KV head compression roundtrip & memory savings
        let head: Vec<f32> = (0..128)
            .map(|i| ((i as f32) * 0.19).sin() * if i == 5 { 6.0 } else { 0.7 })
            .collect();
        let (q, sc, seed) = CpuResidentEngine::turbo_kv_quantize_head(3, &head);
        assert_eq!(q.len(), 128);
        assert!(q.len() < std::mem::size_of_val(head.as_slice()));
        let dq = crate::kv_turbo::dequantize_rotated_i8(&q, sc);
        let rec = crate::kv_turbo::turbo_unrotate(&dq, head.len(), seed);
        let rmse = (head
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / head.len() as f32)
            .sqrt();
        assert!(rmse < 0.05, "turbo KV RMSE too high: {rmse}");

        // U2: Flash streamer EPERM/EINVAL fallback plan
        let (plan, warn) = CpuResidentEngine::plan_cold_layer_stream(
            oktin_hw::profile::StorageClass::Nvme,
            4096,
            512,
            8192,
            128 * 1024,
            Some("EPERM"),
        );
        assert!(warn.is_some());
        assert_eq!(
            plan.strategy,
            oktin_hw::profile::IoStrategy::PosixPreadMadvise
        );
        assert_eq!(plan.bundle_offset % 4096, 0);

        // BitNet b1.58: refuse dense model cleanly, accept native ternary
        let packed = crate::bitnet_158::pack_ternary_2bit(&[1, -1, 0, 1]);
        assert!(
            CpuResidentEngine::run_ternary_matvec_checked(
                "Qwen2ForCausalLM",
                &packed,
                &[1.0, 2.0, 3.0, 4.0],
                1,
                4,
                1.0,
            )
            .is_err()
        );
        let y = CpuResidentEngine::run_ternary_matvec_checked(
            "BitNetForCausalLM",
            &packed,
            &[1.0, 2.0, 3.0, 4.0],
            1,
            4,
            1.0,
        )
        .expect("native ternary");
        assert!((y[0] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_ngram_speculative_cpu_exact_greedy_parity() {
        let (hidden, q_dim, kv_dim, inter_dim, vocab) = (16usize, 16, 8, 8, 16);
        let (n_h, n_kv, hd) = (4usize, 2, 4);
        let cfg = CpuModelConfig {
            hidden,
            q_dim,
            kv_dim,
            inter_dim,
            vocab,
            num_heads: n_h,
            num_kv_heads: n_kv,
            head_dim: hd,
            rotary_dim: hd,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq: 64,
            rmsnorm_unit_offset: false,
            scale_embeddings: false,
            use_gelu_tanh: false,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: Some(30.0),
            is_moe: false,
        };
        let make_w = |rows: usize, cols: usize, seed: usize| -> HostWeight {
            let bytes: Vec<u8> = (0..rows * cols)
                .map(|i| (((i * 7 + seed) % 11) as f32 - 5.0) * 0.09)
                .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            HostWeight::from_bf16_with_tier(&bytes, rows, cols, None)
        };
        let make_engine = || {
            let layer = CpuLayer {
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
            CpuResidentEngine {
                rope: Rope::new(hd, cfg.rope_theta),
                embed: make_w(vocab, hidden, 9),
                layers: vec![layer],
                final_norm: vec![1.0f32; hidden],
                lm_head: Some(make_w(vocab, hidden, 11)),
                score_head: None,
                cfg: cfg.clone(),
                sampling: SamplingConfig {
                    temperature: 0.0,
                    ..SamplingConfig::default()
                },
                rng_state: 42,
                repetition_penalty: 1.15,
                repetition_window: 8,
                cached_tokens: Vec::new(),
                decode_scratch: CpuDecodeScratch::default(),
                logits_scratch: Vec::new(),
                prefill_chunk: 8,
                yield_ms: 0,
                moe_cache: crate::moe_cache::MoeExpertCache::new(false, 8),
                use_turbo_kv: false,
                is_native_ternary: false,
                cold_stream_plan: None,
            }
        };
        // Repeating prompt forces n-gram proposals to trigger immediately.
        let prompt = [1u32, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];
        let mut eng_ref = make_engine();
        let mut ref_out = Vec::new();
        eng_ref.generate_stream(&prompt, 12, None, |t| {
            ref_out.push(t);
            true
        });

        let mut eng_spec = make_engine();
        let mut spec_out = Vec::new();
        let (_c, _p, g, stats) =
            eng_spec.generate_ngram_speculative_stream(&prompt, 12, None, 4, |t| {
                spec_out.push(t);
                true
            });
        assert_eq!(g, ref_out.len());
        assert_eq!(spec_out, ref_out, "n-gram greedy parity mismatch");
        assert!(
            eng_spec.cached_tokens.len() >= eng_ref.cached_tokens.len()
                && eng_spec.cached_tokens.len() <= prompt.len() + spec_out.len()
        );
        assert_eq!(
            &eng_spec.cached_tokens[..eng_ref.cached_tokens.len()],
            &eng_ref.cached_tokens[..]
        );
        assert!(stats.rounds > 0 && stats.proposed > 0);

        // max_seq boundary: bonus token must never emit past max_seq (parity with generate_stream).
        let mut eng_ref_b = make_engine();
        let mut eng_spec_b = make_engine();
        let long_prompt: Vec<u32> = (0..62).map(|i| (i % 5) as u32 + 1).collect();
        let mut ref_b = Vec::new();
        eng_ref_b.generate_stream(&long_prompt, 10, None, |t| {
            ref_b.push(t);
            true
        });
        let mut spec_b = Vec::new();
        eng_spec_b.generate_ngram_speculative_stream(&long_prompt, 10, None, 4, |t| {
            spec_b.push(t);
            true
        });
        assert_eq!(spec_b, ref_b, "max_seq boundary bonus parity mismatch");
        assert!(long_prompt.len() + spec_b.len() <= cfg.max_seq);
    }
}
