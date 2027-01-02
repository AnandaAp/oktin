#[cfg(feature = "cuda")]
use super::ffi::*;
#[cfg(feature = "cuda")]
use super::*;
#[cfg(feature = "cuda")]
use crate::CudaError;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

#[cfg(feature = "cuda")]
#[inline]
pub(super) fn splitmix64_step(state: u64) -> u64 {
    let mut z = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(feature = "cuda")]
impl ResidentCudaEngine {
    /// Runs a single token forward pass entirely inside GPU VRAM and returns the greedy next token ID.
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<u32, CudaError> {
        self.forward_token_impl(token_id, pos, true)
    }

    pub(super) fn forward_token_impl(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<u32, CudaError> {
        self.ensure_kv_allocated()?;
        #[cfg(feature = "qwen4-cuda")]
        if self.is_qwen4_moe() {
            return self.forward_qwen4_token(token_id, pos, None, compute_logits);
        }
        if self.use_cuda_graph {
            if self.cpu_layer_count() == 0 {
                return self.forward_token_graph(token_id, pos, compute_logits);
            }
            return self.forward_token_hybrid_graph(token_id, pos, compute_logits);
        }
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        unsafe {
            oktin_cuda_set_active_stream(self.decode_stream);
        }
        let mut unwind_sync_guard = StreamGuard(self.decode_stream);
        let cfg = &self.cfg;
        let tid = (token_id as usize) % cfg.vocab;
        let seq_len = (pos + 1).min(cfg.max_seq);
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        unsafe {
            match self.embed_w {
                DeviceWeight::Bf16(ref b) => chk(oktin_embed_lookup_bf16(
                    b.as_ptr(),
                    tid as i32,
                    cfg.hidden as i32,
                    self.d_hidden.as_f32_ptr(),
                ))?,
                DeviceWeight::Q4 {
                    ref data,
                    ref scales,
                } => chk(oktin_embed_lookup_q4(
                    data.as_ptr() as *const u8,
                    scales.as_ptr() as *const c_void,
                    tid as i32,
                    cfg.hidden as i32,
                    self.d_hidden.as_f32_ptr(),
                ))?,
            }

            for (i, layer) in self.layers.iter().enumerate() {
                chk(oktin_bf16_rmsnorm(
                    self.d_hidden.as_f32_ptr(),
                    layer.in_norm.as_ptr(),
                    self.d_normed.as_f32_ptr(),
                    1,
                    cfg.hidden as i32,
                    cfg.rms_eps,
                ))?;

                chk(layer.q_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_q.as_f32_ptr(),
                    cfg.q_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(layer.k_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_k.as_f32_ptr(),
                    cfg.kv_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(layer.v_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_v.as_f32_ptr(),
                    cfg.kv_dim as i32,
                    cfg.hidden as i32,
                ))?;

                if let Some(ref b) = layer.q_b {
                    chk(oktin_add_bf16_bias(
                        self.d_q.as_f32_ptr(),
                        b.as_ptr(),
                        cfg.q_dim as i32,
                    ))?;
                }
                if let Some(ref b) = layer.k_b {
                    chk(oktin_add_bf16_bias(
                        self.d_k.as_f32_ptr(),
                        b.as_ptr(),
                        cfg.kv_dim as i32,
                    ))?;
                }
                if let Some(ref b) = layer.v_b {
                    chk(oktin_add_bf16_bias(
                        self.d_v.as_f32_ptr(),
                        b.as_ptr(),
                        cfg.kv_dim as i32,
                    ))?;
                }

                let q_norm_ptr = layer
                    .q_norm
                    .as_ref()
                    .map_or(std::ptr::null(), |n| n.as_ptr() as *const c_void);
                let k_norm_ptr = layer
                    .k_norm
                    .as_ref()
                    .map_or(std::ptr::null(), |n| n.as_ptr() as *const c_void);

                match self.kv_quant {
                    oktin_protocol::KvMode::K8V4
                    | oktin_protocol::KvMode::Turbo
                    | oktin_protocol::KvMode::Affine4 => {
                        chk(oktin_rope_kv_append_k8v4_batch(
                            self.d_q.as_f32_ptr(),
                            self.d_k.as_f32_ptr(),
                            self.d_v.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *mut i8,
                            self.v_caches[i].as_ptr() as *mut u8,
                            self.k_scales[i].as_f32_ptr(),
                            self.v_scales[i].as_f32_ptr(),
                            self.d_inv_freq.as_f32_ptr(),
                            1,
                            pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            cfg.rotary_dim as i32,
                            q_norm_ptr,
                            k_norm_ptr,
                            cfg.rms_eps,
                        ))?;
                        chk(oktin_gqa_attention_kv_k8v4_batch(
                            self.d_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *const i8,
                            self.v_caches[i].as_ptr() as *const u8,
                            self.k_scales[i].as_f32_ptr() as *const f32,
                            self.v_scales[i].as_f32_ptr() as *const f32,
                            self.d_attn.as_f32_ptr(),
                            1,
                            pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            scale,
                        ))?;
                    }
                    oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
                        chk(oktin_rope_kv_append_q8_batch(
                            self.d_q.as_f32_ptr(),
                            self.d_k.as_f32_ptr(),
                            self.d_v.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *mut i8,
                            self.v_caches[i].as_ptr() as *mut i8,
                            self.k_scales[i].as_f32_ptr(),
                            self.v_scales[i].as_f32_ptr(),
                            self.d_inv_freq.as_f32_ptr(),
                            1,
                            pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            cfg.rotary_dim as i32,
                            q_norm_ptr,
                            k_norm_ptr,
                            cfg.rms_eps,
                        ))?;
                        chk(oktin_gqa_attention_kv_q8_batch(
                            self.d_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *const i8,
                            self.v_caches[i].as_ptr() as *const i8,
                            self.k_scales[i].as_f32_ptr() as *const f32,
                            self.v_scales[i].as_f32_ptr() as *const f32,
                            self.d_attn.as_f32_ptr(),
                            1,
                            pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            scale,
                        ))?;
                    }
                    oktin_protocol::KvMode::Bf16 => {
                        // Match prefill and graph decode: partial rotary dimensions and
                        // per-head Q/K normalization must use the same positions and basis.
                        chk(oktin_rope_kv_append_batch(
                            self.d_q.as_f32_ptr(),
                            self.d_k.as_f32_ptr(),
                            self.d_v.as_f32_ptr(),
                            self.k_caches[i].as_ptr(),
                            self.v_caches[i].as_ptr(),
                            self.d_inv_freq.as_f32_ptr(),
                            1,
                            pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            cfg.rotary_dim as i32,
                            q_norm_ptr,
                            k_norm_ptr,
                            cfg.rms_eps,
                            0,
                            0,
                            0,
                        ))?;
                        chk(oktin_gqa_attention_kv_bf16(
                            self.d_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr(),
                            self.v_caches[i].as_ptr(),
                            self.d_attn.as_f32_ptr(),
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            seq_len as i32,
                            scale,
                        ))?;
                    }
                }

                if cfg.q_dim.is_multiple_of(64) {
                    if let Some((ow, os)) = layer.o_w.q4_ptrs() {
                        chk(oktin_quantize_q8_g64(
                            self.d_attn.as_f32_ptr(),
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            cfg.q_dim as i32,
                        ))?;
                        chk(oktin_q4_gemv_dp4a(
                            ow,
                            os,
                            std::ptr::null(),
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            self.d_proj.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.q_dim as i32,
                        ))?;
                    } else {
                        chk(layer.o_w.gemv(
                            self.d_attn.as_f32_ptr(),
                            self.d_proj.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.q_dim as i32,
                        ))?;
                    }
                } else {
                    chk(layer.o_w.gemv(
                        self.d_attn.as_f32_ptr(),
                        self.d_proj.as_f32_ptr(),
                        cfg.hidden as i32,
                        cfg.q_dim as i32,
                    ))?;
                }
                chk(oktin_add_inplace_f32(
                    self.d_hidden.as_f32_ptr(),
                    self.d_proj.as_f32_ptr(),
                    cfg.hidden as i32,
                ))?;

                chk(oktin_bf16_rmsnorm(
                    self.d_hidden.as_f32_ptr(),
                    layer.post_norm.as_ptr(),
                    self.d_normed.as_f32_ptr(),
                    1,
                    cfg.hidden as i32,
                    cfg.rms_eps,
                ))?;
                chk(layer.gate_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_gate.as_f32_ptr(),
                    cfg.inter_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(layer.up_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_up.as_f32_ptr(),
                    cfg.inter_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(oktin_swiglu_silu_mul(
                    self.d_gate.as_f32_ptr(),
                    self.d_up.as_f32_ptr(),
                    self.d_gate.as_f32_ptr(),
                    cfg.inter_dim as i32,
                ))?;
                chk(layer.down_w.gemv(
                    self.d_gate.as_f32_ptr(),
                    self.d_proj.as_f32_ptr(),
                    cfg.hidden as i32,
                    cfg.inter_dim as i32,
                ))?;
                chk(oktin_add_inplace_f32(
                    self.d_hidden.as_f32_ptr(),
                    self.d_proj.as_f32_ptr(),
                    cfg.hidden as i32,
                ))?;
            }

            // Hybrid CPU overflow layers (via `oktin_backend::HybridCpuOverflow`).
            if let Some(overflow) = &mut self.cpu_overflow {
                if self.host_hidden_scratch.len() != cfg.hidden {
                    self.host_hidden_scratch.resize(cfg.hidden, 0.0);
                }
                chk(oktin_cuda_memcpy_d2h_async(
                    self.host_hidden_scratch.as_mut_ptr() as *mut c_void,
                    self.d_hidden.as_ptr(),
                    cfg.hidden * 4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
                overflow.forward_layers(&mut self.host_hidden_scratch, pos);
                // Stream-ordered H2D + sync ensures pageable `host_hidden_scratch` is never
                // live across a subsequent `compute_logits == false` early return.
                chk(oktin_cuda_memcpy_h2d_async(
                    self.d_hidden.as_ptr(),
                    self.host_hidden_scratch.as_ptr() as *const c_void,
                    cfg.hidden * 4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
            }

            if !compute_logits {
                unwind_sync_guard.0 = std::ptr::null_mut();
                return Ok(0);
            }

            chk(oktin_bf16_rmsnorm(
                self.d_hidden.as_f32_ptr(),
                self.final_norm_w.as_ptr(),
                self.d_normed.as_f32_ptr(),
                1,
                cfg.hidden as i32,
                cfg.rms_eps,
            ))?;

            if let Some(ref lm) = self.lm_head_w {
                chk(lm.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    cfg.hidden as i32,
                ))?;
            } else {
                chk(self.embed_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    cfg.hidden as i32,
                ))?;
            }

            if self.repetition_penalty > 1.0 && !self.cached_tokens.is_empty() {
                let win = self.repetition_window.min(128);
                let start = self.cached_tokens.len().saturating_sub(win);
                // Deduplicate recent token IDs so each token is penalized only once per step.
                self.recent_unique_scratch.clear();
                for &tok in &self.cached_tokens[start..] {
                    if !self.recent_unique_scratch.contains(&tok) {
                        self.recent_unique_scratch.push(tok);
                    }
                }
                if !self.recent_unique_scratch.is_empty() {
                    let bytes = self.recent_unique_scratch.len() * 4;
                    // Stream-ordered H2D on `decode_stream` (`cudaStreamNonBlocking`) prevents
                    // cross-stream races with legacy stream-0 `cudaMemcpy`.
                    chk(oktin_cuda_memcpy_h2d_async(
                        self.d_recent_tokens.as_ptr(),
                        self.recent_unique_scratch.as_ptr() as *const c_void,
                        bytes,
                        self.decode_stream,
                    ))?;
                    chk(oktin_apply_repetition_penalty(
                        self.d_logits.as_f32_ptr(),
                        cfg.vocab as i32,
                        self.d_recent_tokens.as_ptr() as *const u32,
                        self.recent_unique_scratch.len() as i32,
                        self.repetition_penalty,
                    ))?;
                }
            }

            if self.sampling.temperature > 0.0
                && self.sampling.top_k == 0
                && self.sampling.top_p >= 1.0
            {
                let seed = self.rng_state;
                self.rng_state = splitmix64_step(self.rng_state);
                chk(oktin_gumbel_argmax_f32(
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    self.sampling.temperature,
                    seed,
                    self.d_argmax_vals.as_f32_ptr(),
                    self.d_argmax_idxs.as_ptr() as *mut u32,
                    self.d_tok_out.as_ptr() as *mut u32,
                ))?;

                let mut next_tok: u32 = 0;
                chk(oktin_cuda_memcpy_d2h_async(
                    &mut next_tok as *mut u32 as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
                unwind_sync_guard.0 = std::ptr::null_mut();
                Ok(next_tok)
            } else if self.sampling.temperature > 0.0 {
                if self.host_logits_scratch.len() != cfg.vocab {
                    self.host_logits_scratch.resize(cfg.vocab, 0.0);
                }
                chk(oktin_cuda_memcpy_d2h_async(
                    self.host_logits_scratch.as_mut_ptr() as *mut c_void,
                    self.d_logits.as_ptr(),
                    cfg.vocab * 4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
                unwind_sync_guard.0 = std::ptr::null_mut();
                Ok(sample_logits(
                    &self.host_logits_scratch,
                    &self.sampling,
                    &mut self.rng_state,
                ))
            } else {
                chk(oktin_argmax_fast(
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    self.d_argmax_vals.as_f32_ptr(),
                    self.d_argmax_idxs.as_ptr() as *mut u32,
                    self.d_tok_out.as_ptr() as *mut u32,
                ))?;

                let mut next_tok: u32 = 0;
                chk(oktin_cuda_memcpy_d2h_async(
                    &mut next_tok as *mut u32 as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
                unwind_sync_guard.0 = std::ptr::null_mut();
                Ok(next_tok)
            }
        }
    }

    /// Generates tokens using longest-common-prefix KV reuse inside VRAM.
    pub fn generate_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        on_token: F,
    ) -> Result<(usize, usize, usize), CudaError>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_stream_with_cancel(
            prompt_tokens,
            max_new_tokens,
            eos_token_id,
            &mut || false,
            on_token,
        )
    }

    /// Generates tokens with mid-chunk prefill cancellation support.
    pub fn generate_stream_with_cancel<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        is_cancelled: &mut dyn FnMut() -> bool,
        mut on_token: F,
    ) -> Result<(usize, usize, usize), CudaError>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Ok((0, 0, 0));
        }
        self.ensure_kv_allocated()?;

        // Prevent silent truncation/hang if prompt approaches or exceeds max_seq
        let effective_prompt: &[u32] = if prompt_tokens.len() >= self.cfg.max_seq {
            let keep = self.cfg.max_seq.saturating_sub(128).max(1);
            let start = prompt_tokens.len() - keep;
            self.clear_kv();
            &prompt_tokens[start..]
        } else {
            prompt_tokens
        };

        let match_len = self
            .cached_tokens
            .iter()
            .zip(effective_prompt.iter())
            .take_while(|&(&a, &b)| a == b)
            .count();
        let max_reuse = effective_prompt.len().saturating_sub(1);
        let common_len = match_len.min(max_reuse);
        self.cached_tokens.truncate(common_len);
        let kvd = self.cfg.kv_dim;
        if let Some(overflow) = &mut self.cpu_overflow {
            overflow.truncate_kv(common_len, kvd);
        }

        let new_prefill = effective_prompt.len().saturating_sub(common_len);
        let last_prompt_idx = effective_prompt.len().saturating_sub(1);
        let mut next_tok = 0u32;
        if new_prefill >= 4 {
            #[cfg(feature = "qwen4-cuda")]
            let tok = if self.is_qwen4_moe() {
                if is_cancelled() {
                    return Ok((common_len, 0, 0));
                }
                self.prefill_qwen4_batch(&effective_prompt[common_len..], common_len, None)?
            } else {
                let Some(tok) = self.prefill_batch_gpu_cancellable(
                    &effective_prompt[common_len..],
                    common_len,
                    is_cancelled,
                )?
                else {
                    return Ok((common_len, 0, 0));
                };
                tok
            };
            #[cfg(not(feature = "qwen4-cuda"))]
            let tok = {
                let Some(tok) = self.prefill_batch_gpu_cancellable(
                    &effective_prompt[common_len..],
                    common_len,
                    is_cancelled,
                )?
                else {
                    return Ok((common_len, 0, 0));
                };
                tok
            };
            next_tok = tok;
            self.cached_tokens
                .extend_from_slice(&effective_prompt[common_len..]);
        } else {
            for (idx, &tok) in effective_prompt.iter().enumerate().skip(common_len) {
                if is_cancelled() {
                    return Ok((common_len, idx.saturating_sub(common_len), 0));
                }
                if idx >= self.cfg.max_seq {
                    break;
                }
                let need_logits = idx == last_prompt_idx || idx + 1 >= self.cfg.max_seq;
                next_tok = self.forward_token_impl(tok, idx, need_logits)?;
                self.cached_tokens.push(tok);
            }
        }

        let mut generated = 0usize;
        let start_gen_pos = effective_prompt.len();
        // Short-circuit before allocating pinned_logits when pipelining is unavailable.
        let can_pipeline = self.use_cuda_graph
            && self.cpu_layer_count() == 0
            && !self.pinned_tok_out.is_null()
            && (self.sampling.temperature <= 0.0
                || self.uses_gpu_gumbel_sampling()
                || self.ensure_pinned_logits());

        for step in 0..max_new_tokens {
            let cur_pos = start_gen_pos + step;
            if cur_pos >= self.cfg.max_seq || eos_token_id == Some(next_tok) {
                break;
            }
            generated += 1;
            self.cached_tokens.push(next_tok);

            let will_continue = step + 1 < max_new_tokens && cur_pos + 1 < self.cfg.max_seq;
            if can_pipeline && will_continue {
                // Launch next token's CUDA Graph asynchronously BEFORE emitting `next_tok`,
                // overlapping 100% of detokenizer + IPC + HTTP SSE work with GPU compute.
                self.launch_token_graph_async(next_tok, cur_pos)?;
                let mut sync_guard = StreamGuard(self.decode_stream);
                let keep_going = on_token(next_tok);
                sync_guard.0 = std::ptr::null_mut();
                let produced = self.finish_token_graph_async()?;
                if !keep_going {
                    break;
                }
                next_tok = produced;
            } else {
                if !on_token(next_tok) {
                    break;
                }
                if will_continue {
                    next_tok = self.forward_token(next_tok, cur_pos)?;
                }
            }
        }

        Ok((common_len, new_prefill, generated))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod gumbel_sampling_tests {
    use super::*;

    fn run_gumbel(logits: &[f32], temp: f32, seed: u64) -> Result<u32, i32> {
        let bytes =
            unsafe { std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4) };
        let d_logits = DeviceBuf::upload_bytes(bytes).expect("upload logits");
        let d_tmp_vals = DeviceBuf::alloc(64 * 4).expect("alloc tmp vals");
        let d_tmp_idxs = DeviceBuf::alloc(64 * 4).expect("alloc tmp idxs");
        let d_out = DeviceBuf::alloc(4).expect("alloc out");
        let rc = unsafe {
            oktin_gumbel_argmax_f32(
                d_logits.as_f32_ptr(),
                logits.len() as i32,
                temp,
                seed,
                d_tmp_vals.as_f32_ptr(),
                d_tmp_idxs.as_ptr() as *mut u32,
                d_out.as_ptr() as *mut u32,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        let sync_rc = unsafe { oktin_cuda_synchronize() };
        assert_eq!(sync_rc, 0, "sync failed: {sync_rc}");
        let mut tok: u32 = 0;
        let cp_rc = unsafe {
            oktin_cuda_memcpy_d2h(&mut tok as *mut u32 as *mut c_void, d_out.as_ptr(), 4)
        };
        assert_eq!(cp_rc, 0, "d2h failed: {cp_rc}");
        Ok(tok)
    }

    #[test]
    fn test_gumbel_argmax_deterministic_and_seed_variation() {
        let logits = vec![0.0f32; 1027];
        let a = run_gumbel(&logits, 1.0, 42).expect("gumbel run a");
        let b = run_gumbel(&logits, 1.0, 42).expect("gumbel run b");
        assert_eq!(a, b, "same seed must produce identical token");
        assert!((a as usize) < logits.len());

        let mut seed = 1u64;
        let mut distinct = std::collections::HashSet::new();
        for _ in 0..16 {
            distinct.insert(run_gumbel(&logits, 1.0, seed).expect("gumbel sample"));
            seed = splitmix64_step(seed);
        }
        assert!(
            distinct.len() >= 8,
            "expected varied samples over flat logits, got only {} distinct",
            distinct.len()
        );
    }

    #[test]
    fn test_gumbel_argmax_low_temp_and_non_finite_handling() {
        let mut logits = vec![0.0f32; 259];
        logits[137] = 50.0;
        logits[0] = f32::NAN;
        logits[1] = f32::INFINITY;
        logits[2] = f32::NEG_INFINITY;
        logits[258] = f32::NAN;

        let tok = run_gumbel(&logits, 0.05, 999).expect("gumbel low temp");
        assert_eq!(tok, 137, "low temperature must select finite maximum");

        let all_bad = vec![f32::NAN, f32::NEG_INFINITY, f32::INFINITY];
        let bad_tok = run_gumbel(&all_bad, 1.0, 7).expect("gumbel all non-finite");
        assert_eq!(bad_tok, 0, "all non-finite logits must safely return 0");

        assert!(
            run_gumbel(&logits, 0.0, 1).is_err(),
            "zero temperature must return error"
        );
        assert!(
            run_gumbel(&logits, f32::NAN, 1).is_err(),
            "NaN temperature must return error"
        );
        assert!(
            run_gumbel(&logits, 1e-40f32, 1).is_err(),
            "subnormal temperature overflowing 1/T must return error"
        );
    }

    #[test]
    fn test_gumbel_argmax_single_element() {
        assert_eq!(run_gumbel(&[3.5f32], 1.0, 123).expect("single logit"), 0);
    }
}

#[cfg(feature = "cuda")]
impl ResidentCudaEngine {
    /// Runs one Qwen4-MoE decode token through 4-stream Hyper-Connections, optional host-staged
    /// layer-1 PLE dilated conv1d, hybrid GDN / FullAttn+QSA layers, and 256-expert Q4_G64 MoE +
    /// shared expert FFN.
    pub fn forward_qwen4_token(
        &mut self,
        token_id: u32,
        pos: usize,
        ple_emb_bf16: Option<&[u16]>,
        compute_logits: bool,
    ) -> Result<u32, CudaError> {
        if !self.is_qwen4_moe() || pos >= self.cfg.max_seq {
            return Err(CudaError::KernelError(-1));
        }
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        unsafe {
            oktin_cuda_set_active_stream(self.decode_stream);
        }
        let _unwind_sync_guard = StreamGuard(self.decode_stream);
        let cfg = &self.cfg;
        let tid = (token_id as usize) % cfg.vocab;
        let seq_len = (pos + 1).min(cfg.max_seq);
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let stream = self.decode_stream;

        let Some(ref mut state) = self.qwen4_state else {
            return Err(CudaError::KernelError(-1));
        };
        let hc_count = state.scratch.hc_count;
        let hidden = cfg.hidden;

        unsafe {
            // 1. Token embedding lookup into d_hidden, then broadcast into hc_count streams in d_hyper.
            match self.embed_w {
                DeviceWeight::Bf16(ref b) => chk(oktin_embed_lookup_bf16(
                    b.as_ptr(),
                    tid as i32,
                    hidden as i32,
                    self.d_hidden.as_f32_ptr(),
                ))?,
                DeviceWeight::Q4 {
                    ref data,
                    ref scales,
                } => chk(oktin_embed_lookup_q4(
                    data.as_ptr() as *const u8,
                    scales.as_ptr() as *const c_void,
                    tid as i32,
                    hidden as i32,
                    self.d_hidden.as_f32_ptr(),
                ))?,
            }
            for c in 0..hc_count {
                let dst = (state.scratch.d_hyper.as_f32_ptr()).add(c * hidden) as *mut c_void;
                chk(oktin_cuda_copy_kv(
                    dst,
                    self.d_hidden.as_ptr(),
                    hidden * 4,
                    stream,
                ))?;
            }

            // 2. Execute hybrid Qwen4-MoE layers.
            for layer in &self.qwen4_layers {
                // Optional layer-1 PLE: host-staged BF16 H2D copy -> dilated conv1d residual into d_hyper.
                if let (Some(ple_w), Some(ple_st), Some(emb)) =
                    (layer.ple.as_ref(), state.ple_state.as_mut(), ple_emb_bf16)
                {
                    let need_bytes = hidden * 2;
                    if emb.len() < hidden || need_bytes > ple_st.pinned_ple_staging.bytes() {
                        return Err(CudaError::KernelError(-1));
                    }
                    let src_bytes =
                        std::slice::from_raw_parts(emb.as_ptr() as *const u8, need_bytes);
                    ple_st.pinned_ple_staging.as_mut_slice()[..need_bytes]
                        .copy_from_slice(src_bytes);
                    chk(oktin_cuda_memcpy_h2d_async(
                        ple_st.d_ple_emb_bf16.as_ptr(),
                        ple_st.pinned_ple_staging.as_ptr(),
                        need_bytes,
                        stream,
                    ))?;
                    ple_gate_dilated_conv_f32_resident(
                        state.scratch.d_hyper.as_f32_ptr(),
                        ple_st.d_ple_emb_bf16.as_ptr() as *const u16,
                        ple_w.key_proj_q4.as_ptr() as *const u8,
                        ple_w.key_proj_s.as_ptr() as *const u16,
                        ple_w.val_proj_q4.as_ptr() as *const u8,
                        ple_w.val_proj_s.as_ptr() as *const u16,
                        ple_w.norm_key.as_f32_ptr(),
                        ple_w.norm_query.as_f32_ptr(),
                        ple_w.norm_conv.as_f32_ptr(),
                        ple_w.conv_w.as_f32_ptr(),
                        ple_st.conv_state.as_f32_ptr(),
                        1,
                        ple_w.hc_count,
                        ple_w.hidden,
                        ple_w.kernel_size,
                        ple_w.dilation,
                        cfg.rms_eps,
                        stream,
                    )?;
                }

                // 2a. Pre-attention HC mix.
                let hc_a = &layer.hc_pre_attn;
                hc_pre_mix_f32_resident(
                    state.scratch.d_hyper.as_f32_ptr(),
                    hc_a.hc_norm.as_f32_ptr(),
                    hc_a.mix_down_q4.as_ptr() as *const u8,
                    hc_a.mix_down_s.as_ptr() as *const u16,
                    hc_a.mix_up_q4.as_ptr() as *const u8,
                    hc_a.mix_up_s.as_ptr() as *const u16,
                    hc_a.inject_q4
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_ptr() as *const u8),
                    hc_a.inject_s
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_ptr() as *const u16),
                    state.scratch.d_mixed.as_f32_ptr(),
                    state.scratch.d_inj_w.as_f32_ptr(),
                    1,
                    hc_a.hc_count,
                    hc_a.hidden,
                    hc_a.lowrank,
                    cfg.rms_eps,
                    stream,
                )?;

                // 2b. Hybrid attention block (LinearGdn vs FullAttn + QSA Indexer).
                match &layer.attn {
                    AttnBlockCuda::FullAttn {
                        q_w,
                        k_w,
                        v_w,
                        o_w,
                        q_norm,
                        k_norm,
                        qsa_indexer,
                    } => {
                        let slot = state
                            .full_attn_pool
                            .layer_to_slot
                            .get(layer.layer_idx)
                            .and_then(|s| *s)
                            .ok_or(CudaError::KernelError(-1))?;
                        if let Some(qsa) = qsa_indexer {
                            let qk_dim = (qsa.n_heads + 1) * qsa.head_dim;
                            chk(qsa.index_qk_proj.gemv(
                                state.scratch.d_mixed.as_f32_ptr(),
                                state.scratch.d_qsa_qk.as_f32_ptr(),
                                qk_dim as i32,
                                hidden as i32,
                            ))?;
                            let d_q_idx = state.scratch.d_qsa_qk.as_f32_ptr();
                            let d_k_idx = d_q_idx.add(qsa.n_heads * qsa.head_dim);
                            qsa_indexer_score_and_mask_f32_resident(
                                d_q_idx,
                                d_k_idx,
                                qsa.q_norm_w.as_f32_ptr(),
                                qsa.k_norm_w.as_f32_ptr(),
                                state.scratch.d_rope_cos.as_f32_ptr(),
                                state.scratch.d_rope_sin.as_f32_ptr(),
                                state.full_attn_pool.indexer_k_comp_bf16[slot].as_ptr() as *mut u16,
                                state.full_attn_pool.indexer_k_tail_f32[slot].as_f32_ptr(),
                                state.full_attn_pool.indexer_tail_len[slot].as_ptr() as *mut i32,
                                state.full_attn_pool.indexer_topk_mask[slot].as_ptr() as *mut i32,
                                1,
                                pos,
                                qsa.n_heads,
                                qsa.head_dim,
                                qsa.compress_ratio,
                                qsa.budget_blocks,
                                qsa.head_dim,
                                cfg.rms_eps,
                                stream,
                            )?;
                        }
                        chk(q_w.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            self.d_q.as_f32_ptr(),
                            cfg.q_dim as i32,
                            hidden as i32,
                        ))?;
                        chk(k_w.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            self.d_k.as_f32_ptr(),
                            cfg.kv_dim as i32,
                            hidden as i32,
                        ))?;
                        chk(v_w.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            self.d_v.as_f32_ptr(),
                            cfg.kv_dim as i32,
                            hidden as i32,
                        ))?;
                        let q_norm_ptr = q_norm
                            .as_ref()
                            .map_or(std::ptr::null(), |n| n.as_ptr() as *const c_void);
                        let k_norm_ptr = k_norm
                            .as_ref()
                            .map_or(std::ptr::null(), |n| n.as_ptr() as *const c_void);
                        chk(oktin_rope_kv_append_batch(
                            self.d_q.as_f32_ptr(),
                            self.d_k.as_f32_ptr(),
                            self.d_v.as_f32_ptr(),
                            state.full_attn_pool.k_caches[slot].as_ptr(),
                            state.full_attn_pool.v_caches[slot].as_ptr(),
                            self.d_inv_freq.as_f32_ptr(),
                            1,
                            pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            cfg.rotary_dim as i32,
                            q_norm_ptr,
                            k_norm_ptr,
                            cfg.rms_eps,
                            -1,
                            0,
                            0,
                        ))?;
                        // Dense GQA fallback; indexer_topk_mask is populated for future sparse fa2_hd256 consumption.
                        chk(oktin_gqa_attention_kv_bf16(
                            self.d_q.as_f32_ptr(),
                            state.full_attn_pool.k_caches[slot].as_ptr(),
                            state.full_attn_pool.v_caches[slot].as_ptr(),
                            self.d_attn.as_f32_ptr(),
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            seq_len as i32,
                            scale,
                        ))?;
                        chk(o_w.gemv(
                            self.d_attn.as_f32_ptr(),
                            state.scratch.d_block_out.as_f32_ptr(),
                            hidden as i32,
                            cfg.q_dim as i32,
                        ))?;
                    }
                    AttnBlockCuda::LinearGdn {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_a,
                        in_proj_b,
                        out_proj,
                        conv_w,
                        conv_b,
                        a_log,
                        dt_bias,
                        norm_w,
                        num_heads,
                        head_dim,
                        conv_dim,
                        conv_kernel_size,
                    } => {
                        let slot = state
                            .gdn_pool
                            .layer_to_slot
                            .get(layer.layer_idx)
                            .and_then(|s| *s)
                            .ok_or(CudaError::KernelError(-1))?;
                        let qk_stride = *num_heads * *head_dim;
                        if *conv_dim * 4 > state.scratch.d_gdn_qkv.bytes()
                            || *conv_dim * 4 > state.scratch.d_gdn_conv_out.bytes()
                            || *num_heads * 4 > state.scratch.d_gdn_a.bytes()
                            || *num_heads * 4 > state.scratch.d_gdn_b.bytes()
                            || qk_stride * 4 > state.scratch.d_gdn_z.bytes()
                            || qk_stride * 4 > state.scratch.d_gdn_out.bytes()
                        {
                            return Err(CudaError::KernelError(-1));
                        }
                        chk(in_proj_qkv.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            state.scratch.d_gdn_qkv.as_f32_ptr(),
                            *conv_dim as i32,
                            hidden as i32,
                        ))?;
                        causal_conv1d_silu_resident(
                            state.scratch.d_gdn_qkv.as_f32_ptr(),
                            state.gdn_pool.conv_states[slot].as_f32_ptr(),
                            conv_w.as_f32_ptr(),
                            conv_b.as_ref().map_or(std::ptr::null(), |b| b.as_f32_ptr()),
                            *conv_dim,
                            *conv_kernel_size,
                            state.scratch.d_gdn_conv_out.as_f32_ptr(),
                        )?;
                        chk(in_proj_a.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            state.scratch.d_gdn_a.as_f32_ptr(),
                            *num_heads as i32,
                            hidden as i32,
                        ))?;
                        chk(in_proj_b.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            state.scratch.d_gdn_b.as_f32_ptr(),
                            *num_heads as i32,
                            hidden as i32,
                        ))?;
                        let d_q_gdn = state.scratch.d_gdn_conv_out.as_f32_ptr();
                        let d_k_gdn = d_q_gdn.add(qk_stride);
                        let d_v_gdn = d_k_gdn.add(qk_stride);
                        deltanet_recurrent_step_resident(
                            state.gdn_pool.recurrent_states[slot].as_f32_ptr(),
                            d_q_gdn,
                            d_k_gdn,
                            d_v_gdn,
                            state.scratch.d_gdn_a.as_f32_ptr(),
                            state.scratch.d_gdn_b.as_f32_ptr(),
                            a_log.as_f32_ptr(),
                            dt_bias.as_f32_ptr(),
                            *num_heads,
                            *head_dim,
                            state.scratch.d_gdn_out.as_f32_ptr(),
                        )?;
                        chk(in_proj_z.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            state.scratch.d_gdn_z.as_f32_ptr(),
                            qk_stride as i32,
                            hidden as i32,
                        ))?;
                        qwen4_gdn_gated_norm_f32_resident(
                            state.scratch.d_gdn_out.as_f32_ptr(),
                            state.scratch.d_gdn_z.as_f32_ptr(),
                            norm_w.as_f32_ptr(),
                            *num_heads,
                            *head_dim,
                            cfg.rms_eps,
                            stream,
                        )?;
                        chk(out_proj.gemv(
                            state.scratch.d_gdn_out.as_f32_ptr(),
                            state.scratch.d_block_out.as_f32_ptr(),
                            hidden as i32,
                            qk_stride as i32,
                        ))?;
                    }
                }

                // 2c. Post-attention HC inject.
                hc_post_inject_f32_resident(
                    state.scratch.d_hyper.as_f32_ptr(),
                    state.scratch.d_block_out.as_f32_ptr(),
                    state.scratch.d_inj_w.as_f32_ptr(),
                    1,
                    hc_a.hc_count,
                    hc_a.hidden,
                    stream,
                )?;

                // 2d. Pre-FFN HC mix.
                let hc_f = &layer.hc_pre_ffn;
                hc_pre_mix_f32_resident(
                    state.scratch.d_hyper.as_f32_ptr(),
                    hc_f.hc_norm.as_f32_ptr(),
                    hc_f.mix_down_q4.as_ptr() as *const u8,
                    hc_f.mix_down_s.as_ptr() as *const u16,
                    hc_f.mix_up_q4.as_ptr() as *const u8,
                    hc_f.mix_up_s.as_ptr() as *const u16,
                    hc_f.inject_q4
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_ptr() as *const u8),
                    hc_f.inject_s
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_ptr() as *const u16),
                    state.scratch.d_mixed.as_f32_ptr(),
                    state.scratch.d_inj_w.as_f32_ptr(),
                    1,
                    hc_f.hc_count,
                    hc_f.hidden,
                    hc_f.lowrank,
                    cfg.rms_eps,
                    stream,
                )?;

                // 2e. FFN block (256-expert Q4_G64 MoE + Shared Expert, or Dense).
                match &layer.ffn {
                    FfnBlockCuda::Dense {
                        gate_w,
                        up_w,
                        down_w,
                    } => {
                        chk(gate_w.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            self.d_gate.as_f32_ptr(),
                            cfg.inter_dim as i32,
                            hidden as i32,
                        ))?;
                        chk(up_w.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            self.d_up.as_f32_ptr(),
                            cfg.inter_dim as i32,
                            hidden as i32,
                        ))?;
                        chk(oktin_swiglu_silu_mul(
                            self.d_gate.as_f32_ptr(),
                            self.d_up.as_f32_ptr(),
                            self.d_gate.as_f32_ptr(),
                            cfg.inter_dim as i32,
                        ))?;
                        chk(down_w.gemv(
                            self.d_gate.as_f32_ptr(),
                            state.scratch.d_block_out.as_f32_ptr(),
                            hidden as i32,
                            cfg.inter_dim as i32,
                        ))?;
                    }
                    FfnBlockCuda::Moe {
                        router_gate_bf16,
                        gate_up_q4,
                        gate_up_s,
                        down_q4,
                        down_s,
                        shared_gate_w,
                        shared_up_w,
                        shared_down_w,
                        shared_gate_scaler,
                        num_experts,
                        inter_dim,
                        shared_inter_dim,
                        norm_topk_prob,
                    } => {
                        moe_router_topk8_f32_resident(
                            state.scratch.d_mixed.as_f32_ptr(),
                            router_gate_bf16.as_ptr() as *const u16,
                            state.scratch.d_moe_topk_idx.as_ptr() as *mut i32,
                            state.scratch.d_moe_topk_w.as_f32_ptr(),
                            1,
                            *num_experts,
                            hidden,
                            *norm_topk_prob,
                            stream,
                        )?;
                        chk(oktin_cuda_zero_async(
                            state.scratch.d_block_out.as_ptr(),
                            hidden * 4,
                            stream,
                        ))?;
                        moe_q4_bf16scale_decode_f32_resident(
                            state.scratch.d_mixed.as_f32_ptr(),
                            gate_up_q4.as_ptr() as *const u8,
                            gate_up_s.as_ptr() as *const u16,
                            down_q4.as_ptr() as *const u8,
                            down_s.as_ptr() as *const u16,
                            state.scratch.d_moe_topk_idx.as_ptr() as *const i32,
                            state.scratch.d_moe_topk_w.as_f32_ptr(),
                            state.scratch.d_block_out.as_f32_ptr(),
                            *num_experts,
                            *inter_dim,
                            hidden,
                            stream,
                        )?;
                        // Shared expert branch gated by sigmoid(shared_gate_scaler(x)) and accumulated.
                        chk(shared_gate_w.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            state.scratch.d_shared_gate.as_f32_ptr(),
                            *shared_inter_dim as i32,
                            hidden as i32,
                        ))?;
                        chk(shared_up_w.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            state.scratch.d_shared_up.as_f32_ptr(),
                            *shared_inter_dim as i32,
                            hidden as i32,
                        ))?;
                        chk(oktin_swiglu_silu_mul(
                            state.scratch.d_shared_gate.as_f32_ptr(),
                            state.scratch.d_shared_up.as_f32_ptr(),
                            state.scratch.d_shared_gate.as_f32_ptr(),
                            *shared_inter_dim as i32,
                        ))?;
                        chk(shared_down_w.gemv(
                            state.scratch.d_shared_gate.as_f32_ptr(),
                            state.scratch.d_shared_out.as_f32_ptr(),
                            hidden as i32,
                            *shared_inter_dim as i32,
                        ))?;
                        chk(shared_gate_scaler.gemv(
                            state.scratch.d_mixed.as_f32_ptr(),
                            state.scratch.d_shared_gate_s.as_f32_ptr(),
                            1,
                            hidden as i32,
                        ))?;
                        qwen4_sigmoid_scale_f32_resident(
                            state.scratch.d_shared_out.as_f32_ptr(),
                            state.scratch.d_shared_gate_s.as_f32_ptr(),
                            hidden,
                            stream,
                        )?;
                        chk(oktin_add_inplace_f32(
                            state.scratch.d_block_out.as_f32_ptr(),
                            state.scratch.d_shared_out.as_f32_ptr(),
                            hidden as i32,
                        ))?;
                    }
                }

                // 2f. Post-FFN HC inject.
                hc_post_inject_f32_resident(
                    state.scratch.d_hyper.as_f32_ptr(),
                    state.scratch.d_block_out.as_f32_ptr(),
                    state.scratch.d_inj_w.as_f32_ptr(),
                    1,
                    hc_f.hc_count,
                    hc_f.hidden,
                    stream,
                )?;
            }

            // 3. Final hyper_connection_mixer collapse (inject_q4 = null) -> d_hidden.
            if let Some(final_hc) = &self.qwen4_final_hc {
                hc_pre_mix_f32_resident(
                    state.scratch.d_hyper.as_f32_ptr(),
                    final_hc.hc_norm.as_f32_ptr(),
                    final_hc.mix_down_q4.as_ptr() as *const u8,
                    final_hc.mix_down_s.as_ptr() as *const u16,
                    final_hc.mix_up_q4.as_ptr() as *const u8,
                    final_hc.mix_up_s.as_ptr() as *const u16,
                    std::ptr::null(),
                    std::ptr::null(),
                    self.d_hidden.as_f32_ptr(),
                    std::ptr::null_mut(),
                    1,
                    final_hc.hc_count,
                    final_hc.hidden,
                    final_hc.lowrank,
                    cfg.rms_eps,
                    stream,
                )?;
            }

            if !compute_logits {
                return Ok(0);
            }

            // 4. Final RMSNorm + LM Head + greedy argmax.
            chk(oktin_bf16_rmsnorm(
                self.d_hidden.as_f32_ptr(),
                self.final_norm_w.as_ptr(),
                self.d_normed.as_f32_ptr(),
                1,
                hidden as i32,
                cfg.rms_eps,
            ))?;
            let head = self.lm_head_w.as_ref().unwrap_or(&self.embed_w);
            chk(head.gemv(
                self.d_normed.as_f32_ptr(),
                self.d_logits.as_f32_ptr(),
                cfg.vocab as i32,
                hidden as i32,
            ))?;
            chk(oktin_argmax_fast(
                self.d_logits.as_f32_ptr(),
                cfg.vocab as i32,
                self.d_argmax_vals.as_f32_ptr(),
                self.d_argmax_idxs.as_ptr() as *mut u32,
                self.d_tok_out.as_ptr() as *mut u32,
            ))?;
            let mut next_tok: u32 = 0;
            chk(oktin_cuda_memcpy_d2h_async(
                &mut next_tok as *mut u32 as *mut c_void,
                self.d_tok_out.as_ptr(),
                4,
                stream,
            ))?;
            chk(oktin_cuda_stream_sync(stream))?;
            Ok(next_tok)
        }
    }
}
