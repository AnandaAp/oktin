#[cfg(feature = "cuda")]
use super::*;
#[cfg(feature = "cuda")]
use crate::CudaError;

#[cfg(feature = "cuda")]
impl ResidentCudaEngine {
    /// Computes the maximum number of paged KV blocks that safely fit in GPU VRAM
    /// using `buffers::compute_dynamic_kv_block_capacity`.
    pub fn dynamic_kv_block_capacity(&self, block_size: usize, util_ratio: f64) -> usize {
        let block_tokens = block_size.max(1) as u64;
        let kv_dim = self.cfg.kv_dim as u64;
        let kv_heads = self.cfg.num_kv_heads as u64;
        let n_layers = self.layers.len() as u64;
        let per_layer_per_token: u64 = match self.kv_quant {
            oktin_protocol::KvMode::Bf16 => kv_dim * 4,
            oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
                kv_dim * 2 + kv_heads * 8
            }
            oktin_protocol::KvMode::K8V4
            | oktin_protocol::KvMode::Turbo
            | oktin_protocol::KvMode::Affine4 => kv_dim + (kv_dim / 2) + kv_heads * 8,
        };
        let bytes_per_block = per_layer_per_token
            .saturating_mul(block_tokens)
            .saturating_mul(n_layers);
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        let rc = unsafe { crate::ffi::oktin_cuda_mem_info_device(0, &mut free_b, &mut total_b) };
        if rc != 0 || total_b == 0 {
            return 0;
        }
        let total_vram_bytes = total_b as u64;
        let free_vram_bytes = free_b as u64;
        let cur_scratch = self
            .prefill_scratch
            .as_ref()
            .map(|sc| sc.total_bytes() as u64)
            .unwrap_or(0);
        super::buffers::compute_dynamic_kv_block_capacity(
            total_vram_bytes,
            free_vram_bytes,
            cur_scratch,
            cur_scratch,
            bytes_per_block,
            util_ratio,
        )
    }

    pub fn graph_buckets(&self) -> &super::graph_buckets::BatchedGraphBucketRegistry {
        &self.graph_buckets
    }

    pub fn graph_buckets_mut(&mut self) -> &mut super::graph_buckets::BatchedGraphBucketRegistry {
        &mut self.graph_buckets
    }

    /// Copy disjoint token ranges on the decode stream without moving any
    /// allocation referenced by a graph. The caller owns slot validity.
    pub fn copy_bf16_kv(&mut self, from: usize, to: usize, count: usize) -> Result<(), CudaError> {
        if self.kv_quant != oktin_protocol::KvMode::Bf16
            || self.cpu_layer_count() != 0
            || self.k_caches.len() != self.layers.len()
            || self.v_caches.len() != self.layers.len()
            || from.abs_diff(to) < count
            || count == 0
            || from.max(to).saturating_add(count) > self.cfg.max_seq
        {
            return Err(CudaError::KernelError(-1));
        }
        let stride = self
            .cfg
            .kv_dim
            .checked_mul(2)
            .ok_or(CudaError::KernelError(-1))?;
        for buf in self.k_caches.iter().chain(&self.v_caches) {
            if stride == 0 || buf.bytes() / stride < from.max(to).saturating_add(count) {
                return Err(CudaError::KernelError(-1));
            }
            // SAFETY: token offsets and length are bounded by this allocation.
            let rc = unsafe {
                oktin_cuda_copy_kv(
                    buf.as_ptr().byte_add(to * stride),
                    buf.as_ptr().byte_add(from * stride),
                    count * stride,
                    self.decode_stream,
                )
            };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
        }
        Ok(())
    }

    pub fn clear_kv(&mut self) {
        self.snapshot_prefix_len = None;
        oktin_protocol::zeroize_u32(&mut self.cached_tokens);
        self.cached_tokens.clear();
        self.seq_pool.reset_all();
        // Zeroize GPU KV caches for strict ZDR session isolation.
        unsafe {
            for buf in self
                .k_caches
                .iter()
                .chain(self.v_caches.iter())
                .chain(self.k_scales.iter())
                .chain(self.v_scales.iter())
            {
                if buf.bytes() > 0 {
                    let _ =
                        ffi::oktin_cuda_zero_async(buf.as_ptr(), buf.bytes(), self.decode_stream);
                }
            }
        }
        unsafe {
            for buf in [
                &self.d_hidden,
                &self.d_normed,
                &self.d_q,
                &self.d_k,
                &self.d_v,
                &self.d_attn,
                &self.d_proj,
                &self.d_gate,
                &self.d_up,
                &self.d_logits,
            ] {
                if buf.bytes() > 0 {
                    let _ =
                        ffi::oktin_cuda_zero_async(buf.as_ptr(), buf.bytes(), self.decode_stream);
                }
            }
        }
        if let Some(qwen4_state) = &mut self.qwen4_state {
            let _ = qwen4_state.clear_zeroize_async(self.decode_stream);
        }
        unsafe {
            if self.decode_stream.is_null() {
                let _ = oktin_cuda_synchronize();
            } else {
                let _ = oktin_cuda_stream_sync(self.decode_stream);
            }
        }
        if let Some(overflow) = &mut self.cpu_overflow {
            overflow.clear_kv();
        }
    }

    /// Re-allocates GPU KV cache buffers if they were previously released by `trim_memory()`.
    pub fn ensure_kv_allocated(&mut self) -> Result<(), CudaError> {
        let n_layers = self.layers.len();
        if self.k_caches.len() == n_layers {
            return Ok(());
        }
        let cfg = &self.cfg;
        let (k_bytes, v_bytes, scale_bytes) = match self.kv_quant {
            oktin_protocol::KvMode::Bf16 => (
                cfg.max_seq * cfg.kv_dim * 2,
                cfg.max_seq * cfg.kv_dim * 2,
                0,
            ),
            oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => (
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * cfg.num_kv_heads * 4,
            ),
            oktin_protocol::KvMode::K8V4
            | oktin_protocol::KvMode::Turbo
            | oktin_protocol::KvMode::Affine4 => (
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * (cfg.kv_dim / 2),
                cfg.max_seq * cfg.num_kv_heads * 4,
            ),
        };
        self.visual_graphs.clear();
        self.k_caches.clear();
        self.v_caches.clear();
        self.k_scales.clear();
        self.v_scales.clear();
        for _ in 0..n_layers {
            self.k_caches.push(DeviceBuf::alloc(k_bytes)?);
            self.v_caches.push(DeviceBuf::alloc(v_bytes)?);
            if scale_bytes > 0 {
                self.k_scales.push(DeviceBuf::alloc(scale_bytes)?);
                self.v_scales.push(DeviceBuf::alloc(scale_bytes)?);
            }
        }
        Ok(())
    }

    /// Reclaims host-side scratch RAM (and hybrid CPU overflow KV if present) without evicting
    /// GPU VRAM KV caches or captured CUDA Graphs.
    pub fn trim_host_ram(&mut self) -> usize {
        let mut reclaimed = 0usize;
        let before_logits = self.host_logits_scratch.capacity();
        self.host_logits_scratch.clear();
        self.host_logits_scratch.shrink_to_fit();
        reclaimed += before_logits.saturating_sub(self.host_logits_scratch.capacity())
            * std::mem::size_of::<f32>();

        let before_hidden = self.host_hidden_scratch.capacity();
        self.host_hidden_scratch.clear();
        self.host_hidden_scratch.shrink_to_fit();
        reclaimed += before_hidden.saturating_sub(self.host_hidden_scratch.capacity())
            * std::mem::size_of::<f32>();

        let before_recent = self.recent_unique_scratch.capacity();
        self.recent_unique_scratch.clear();
        self.recent_unique_scratch.shrink_to_fit();
        reclaimed += before_recent.saturating_sub(self.recent_unique_scratch.capacity())
            * std::mem::size_of::<u32>();

        if let Some(overflow) = &mut self.cpu_overflow {
            overflow.clear_kv();
            // Keep GPU prefix cache cursor in sync with the cleared CPU overflow KV cache
            // so the next hybrid request re-prefills from pos 0 instead of panicking OOB.
            oktin_protocol::zeroize_u32(&mut self.cached_tokens);
            self.cached_tokens.clear();
        }
        reclaimed
    }

    /// Reclaims temporary working-set VRAM (prefill scratch, speculative verify logits,
    /// captured CUDA graphs, and GPU KV caches) without unloading model weights or exiting.
    /// Next request transparently re-allocates KV buffers and re-captures graphs.
    pub fn trim_vram(&mut self) -> usize {
        let mut reclaimed = 0usize;
        self.visual_graphs.clear();
        if let Some(sc) = self.prefill_scratch.take() {
            reclaimed += sc.total_bytes();
        }
        if let Some((_, buf)) = self.verify_logits.take() {
            reclaimed += buf.bytes();
        }
        unsafe {
            if !self.cuda_graph.is_null() || !self.cuda_graph_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph, self.cuda_graph_exec);
                self.cuda_graph = std::ptr::null_mut();
                self.cuda_graph_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_long.is_null() || !self.cuda_graph_long_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph_long, self.cuda_graph_long_exec);
                self.cuda_graph_long = std::ptr::null_mut();
                self.cuda_graph_long_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_kv.is_null() || !self.cuda_graph_kv_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph_kv, self.cuda_graph_kv_exec);
                self.cuda_graph_kv = std::ptr::null_mut();
                self.cuda_graph_kv_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_kv_long.is_null() || !self.cuda_graph_kv_long_exec.is_null() {
                let _ =
                    oktin_cuda_graph_destroy(self.cuda_graph_kv_long, self.cuda_graph_kv_long_exec);
                self.cuda_graph_kv_long = std::ptr::null_mut();
                self.cuda_graph_kv_long_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_head.is_null() || !self.cuda_graph_head_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph_head, self.cuda_graph_head_exec);
                self.cuda_graph_head = std::ptr::null_mut();
                self.cuda_graph_head_exec = std::ptr::null_mut();
            }
        }
        reclaimed += self.kv_cache_bytes();
        self.visual_graphs.clear();
        self.k_caches.clear();
        self.v_caches.clear();
        self.k_scales.clear();
        self.v_scales.clear();
        self.clear_kv();
        reclaimed
    }

    /// Reclaims both host-side scratch RAM and temporary working-set VRAM.
    pub fn trim_memory(&mut self) -> usize {
        self.trim_host_ram() + self.trim_vram()
    }

    pub fn total_vram_bytes(&self) -> usize {
        let mut sum = self.embed_w.bytes() + self.final_norm_w.bytes();
        sum += self.ffn_scales.iter().map(DeviceBuf::bytes).sum::<usize>();
        if let Some(ref lh) = self.lm_head_w {
            sum += lh.bytes();
        }
        if let Some((ref sh, _)) = self.score_head {
            sum += sh.bytes();
        }
        for l in &self.layers {
            sum += l.in_norm.bytes()
                + l.q_w.bytes()
                + l.k_w.bytes()
                + l.v_w.bytes()
                + l.o_w.bytes()
                + l.post_norm.bytes()
                + l.gate_w.bytes()
                + l.up_w.bytes()
                + l.down_w.bytes();
            if let Some(ref b) = l.q_b {
                sum += b.bytes();
            }
            if let Some(ref b) = l.k_b {
                sum += b.bytes();
            }
            if let Some(ref b) = l.v_b {
                sum += b.bytes();
            }
            if let Some(ref n) = l.q_norm {
                sum += n.bytes();
            }
            if let Some(ref n) = l.k_norm {
                sum += n.bytes();
            }
        }
        for c in &self.k_caches {
            sum += c.bytes();
        }
        for c in &self.v_caches {
            sum += c.bytes();
        }
        for c in &self.k_scales {
            sum += c.bytes();
        }
        for c in &self.v_scales {
            sum += c.bytes();
        }
        sum
    }

    /// Updates live Elastic Resource Governor hints (prefill chunk cap and inter-chunk yield).
    pub fn set_governor_hints(&mut self, prefill_chunk: usize, yield_ms: u64) {
        self.governor_prefill_chunk = prefill_chunk;
        self.governor_yield_ms = yield_ms;
    }

    /// Attaches lock-free shared governor hints read mid-stream during prefill and decode.
    pub fn set_live_governor_hints(
        &mut self,
        hints: std::sync::Arc<oktin_protocol::LiveGovernorHints>,
    ) {
        self.live_hints = Some(hints);
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.k_caches
            .iter()
            .chain(self.v_caches.iter())
            .chain(self.k_scales.iter())
            .chain(self.v_scales.iter())
            .map(|c| c.bytes())
            .sum()
    }

    pub fn weights_bytes(&self) -> usize {
        self.total_vram_bytes()
            .saturating_sub(self.kv_cache_bytes())
    }

    pub fn scratch_bytes(&self) -> usize {
        self.d_hidden.bytes()
            + self.d_normed.bytes()
            + self.d_q.bytes()
            + self.d_k.bytes()
            + self.d_v.bytes()
            + self.d_attn.bytes()
            + self.d_proj.bytes()
            + self.d_gate.bytes()
            + self.d_up.bytes()
            + self.d_logits.bytes()
            + self.d_recent_tokens.bytes()
            + self.d_params.bytes()
            + self.d_tok_out.bytes()
            + self.d_inv_freq.bytes()
            + self.d_x_pairs.bytes()
            + self.d_x_scales.bytes()
            + self.d_x_bias.bytes()
            + self.d_argmax_vals.bytes()
            + self.d_argmax_idxs.bytes()
            + self.d_split_acc.as_ref().map_or(0, |b| b.bytes())
            + self.d_split_m.as_ref().map_or(0, |b| b.bytes())
            + self.d_split_l.as_ref().map_or(0, |b| b.bytes())
    }

    /// Truncates the resident CUDA KV cache and `cached_tokens` to at most `new_len` tokens.
    /// Used by Phase 2A exact prefix-split tombstoning to halt strictly at the validated
    /// block boundary prior to any modified or tombstoned block.
    ///
    /// Note: `ResidentCudaEngine` currently only runs standard GQA/MHA transformer layers
    /// (no recurrent/linear-attention state); if hybrid recurrent layers are ever added,
    /// fall back to `self.clear_kv()` just like `CpuResidentEngine::truncate_kv`.
    pub fn truncate_kv(&mut self, new_len: usize) {
        if new_len == 0 || new_len > self.cfg.max_seq {
            self.clear_kv();
            return;
        }
        if let Some(len) = &mut self.snapshot_prefix_len {
            *len = (*len).min(new_len);
        }
        if new_len < self.cached_tokens.len() {
            oktin_protocol::zeroize_u32(&mut self.cached_tokens[new_len..]);
            self.cached_tokens.truncate(new_len);
        }
        let kvd = self.cfg.kv_dim;
        if let Some(overflow) = &mut self.cpu_overflow {
            overflow.truncate_kv(new_len, kvd);
        }
    }

    /// Admits queued requests from `BatchScheduler` for continuous multi-sequence GPU decode.
    /// Returns RAII slot guards that automatically release GPU/scheduler capacity on drop/cancel.
    pub fn admit_batch_slots(
        &self,
        scheduler: &oktin_scheduler::BatchScheduler,
    ) -> Vec<oktin_scheduler::ActiveSlotGuard> {
        scheduler.admit_next_batch()
    }
}

#[cfg(feature = "cuda")]
impl oktin_backend::ComputeBackend for ResidentCudaEngine {
    fn kv_transfer(&mut self) -> Option<&mut dyn oktin_backend::KvTransfer> {
        Some(self)
    }

    fn restore_prefix_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if self.paged_config.is_some() || self.snapshot_prefix_len != Some(tokens.len()) {
            return Err("token history does not match the contiguous CUDA KV prefix".into());
        }
        let mut history = Vec::new();
        history
            .try_reserve_exact(tokens.len())
            .map_err(|_| "token history allocation failed")?;
        history.extend_from_slice(tokens);
        oktin_protocol::zeroize_u32(&mut self.cached_tokens);
        self.cached_tokens = history;
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        "cuda"
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        if tokens.is_empty() {
            return Err(oktin_protocol::EngineError::new(
                "empty_prompt",
                "prefill requires at least 1 token",
            ));
        }
        if tokens.len() > self.cfg.max_seq {
            return Err(oktin_protocol::EngineError::new(
                "ctx_overflow",
                format!(
                    "prefill length {} exceeds max_seq {}",
                    tokens.len(),
                    self.cfg.max_seq
                ),
            ));
        }
        self.ensure_kv_allocated()
            .map_err(|e| oktin_protocol::EngineError::new("cuda_kv", e.to_string()))?;
        self.clear_kv();
        let mut last_tok = tokens[0];
        // Batch-prefill `tokens[..len - 1]` and evaluate the final token via `forward_token`
        // so `d_logits` has identical repetition-penalty semantics for all prompt lengths.
        if tokens.len() >= 5 {
            let prefix = &tokens[..tokens.len() - 1];
            let last_idx = tokens.len() - 1;
            match self.prefill_batch_gpu(prefix, 0) {
                Ok(_) => {
                    self.cached_tokens.extend_from_slice(prefix);
                    last_tok = self
                        .forward_token(tokens[last_idx], last_idx)
                        .map_err(|e| {
                            oktin_protocol::EngineError::new("cuda_prefill", e.to_string())
                        })?;
                    self.cached_tokens.push(tokens[last_idx]);
                }
                Err(_) => {
                    self.clear_kv();
                    for (pos, &tok) in tokens.iter().enumerate() {
                        last_tok = self.forward_token(tok, pos).map_err(|e| {
                            oktin_protocol::EngineError::new("cuda_prefill", e.to_string())
                        })?;
                        self.cached_tokens.push(tok);
                    }
                }
            }
        } else {
            for (pos, &tok) in tokens.iter().enumerate() {
                last_tok = self
                    .forward_token(tok, pos)
                    .map_err(|e| oktin_protocol::EngineError::new("cuda_prefill", e.to_string()))?;
                self.cached_tokens.push(tok);
            }
        }
        let mut logits = vec![0.0f32; self.cfg.vocab];
        let bytes = logits.len() * std::mem::size_of::<f32>();
        let rc = unsafe {
            let cp = oktin_cuda_memcpy_d2h_async(
                logits.as_mut_ptr() as *mut c_void,
                self.d_logits.as_ptr() as *const c_void,
                bytes,
                self.decode_stream,
            );
            if cp != 0 {
                cp
            } else {
                oktin_cuda_stream_sync(self.decode_stream)
            }
        };
        if rc != 0 {
            return Err(oktin_protocol::EngineError::new(
                "cuda_d2h",
                format!("failed to copy logits from GPU (rc={rc})"),
            ));
        }
        let _ = last_tok;
        Ok(logits)
    }

    fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        self.ensure_kv_allocated()
            .map_err(|e| oktin_protocol::EngineError::new("cuda_kv", e.to_string()))?;
        if let Some(len) = self.snapshot_prefix_len {
            if pos != len || pos >= self.cfg.max_seq {
                return Err(oktin_protocol::EngineError::new(
                    "cuda_kv",
                    "decode position does not follow the restored prefix",
                ));
            }
            if self.repetition_penalty > 1.0 && self.cached_tokens.len() != pos {
                return Err(oktin_protocol::EngineError::new(
                    "cuda_kv",
                    "restored token history is required for repetition penalty",
                ));
            }
        }
        self.forward_token(token_id, pos)
            .map_err(|e| oktin_protocol::EngineError::new("cuda_decode", e.to_string()))?;
        if self.snapshot_prefix_len.is_some() {
            self.snapshot_prefix_len = Some(pos + 1);
        }
        if self.cached_tokens.len() == pos {
            self.cached_tokens.push(token_id);
        }
        let mut logits = vec![0.0f32; self.cfg.vocab];
        let bytes = logits.len() * std::mem::size_of::<f32>();
        let rc = unsafe {
            let cp = oktin_cuda_memcpy_d2h_async(
                logits.as_mut_ptr() as *mut c_void,
                self.d_logits.as_ptr() as *const c_void,
                bytes,
                self.decode_stream,
            );
            if cp != 0 {
                cp
            } else {
                oktin_cuda_stream_sync(self.decode_stream)
            }
        };
        if rc != 0 {
            return Err(oktin_protocol::EngineError::new(
                "cuda_d2h",
                format!("failed to copy logits from GPU (rc={rc})"),
            ));
        }
        Ok(logits)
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
        self.ensure_kv_allocated()
            .map_err(|e| oktin_protocol::EngineError::new("cuda_kv", e.to_string()))?;
        Ok(self.kv_cache_bytes())
    }

    fn trim(&mut self) -> usize {
        self.trim_memory()
    }

    fn stats(&self) -> oktin_backend::BackendStats {
        let kv_bytes = self.kv_cache_bytes() as u64;
        let total = self.total_vram_bytes() as u64;
        oktin_backend::BackendStats {
            active_kv_bytes: kv_bytes,
            weights_bytes: total.saturating_sub(kv_bytes),
            gpu_layers: self.layers.len(),
            cpu_layers: self.cpu_layer_count(),
        }
    }
}

/// Multi-sequence GPU KV slot allocator binding `seq_id` -> isolated KV slot index.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct MultiSeqKvPool {
    max_slots: usize,
    slot_bytes: usize,
    owners: Vec<Option<u64>>,
}

#[cfg(feature = "cuda")]
impl MultiSeqKvPool {
    pub fn new(max_slots: usize, slot_bytes: usize) -> Self {
        let cap = max_slots.max(1);
        Self {
            max_slots: cap,
            slot_bytes,
            owners: vec![None; cap],
        }
    }

    /// Allocates (or returns the existing) isolated KV slot index for `seq_id`.
    pub fn allocate_slot(&mut self, seq_id: u64) -> Option<usize> {
        if let Some(existing) = self.owners.iter().position(|&o| o == Some(seq_id)) {
            return Some(existing);
        }
        let free = self.owners.iter().position(|o| o.is_none())?;
        self.owners[free] = Some(seq_id);
        Some(free)
    }

    /// Releases the KV slot owned by `seq_id`.
    pub fn release_slot(&mut self, seq_id: u64) -> bool {
        if let Some(idx) = self.owners.iter().position(|&o| o == Some(seq_id)) {
            self.owners[idx] = None;
            true
        } else {
            false
        }
    }

    /// Returns the byte offset into the contiguous GPU KV pool for `seq_id`.
    pub fn slot_offset(&self, seq_id: u64) -> Option<usize> {
        self.owners
            .iter()
            .position(|&o| o == Some(seq_id))
            .map(|idx| idx * self.slot_bytes)
    }

    pub fn active_slots(&self) -> usize {
        self.owners.iter().filter(|o| o.is_some()).count()
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Clears host-side slot ownership metadata only. Callers must invoke
    /// `ResidentCudaEngine::clear_kv()` for GPU VRAM zeroization under `ZdrMode::Strict`.
    pub fn reset_all(&mut self) {
        self.owners.fill(None);
    }
}

/// Safe query for current CUDA compute capability `(major, minor)`.
#[cfg(feature = "cuda")]
pub fn cuda_sm_version() -> Result<(i32, i32), CudaError> {
    let mut major = 0i32;
    let mut minor = 0i32;
    let rc = unsafe { ffi::oktin_cuda_sm_version(&mut major, &mut minor) };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok((major, minor))
}

/// Returns `true` when the active CUDA GPU is Hopper (`sm_90+`) or newer with TMA/WGMMA support.
#[cfg(feature = "cuda")]
pub fn cuda_supports_tma_wgmma() -> bool {
    unsafe { ffi::oktin_cuda_supports_tma_wgmma() != 0 }
}

/// Resets the CUDA L2 persistence window.
#[cfg(feature = "cuda")]
pub fn cuda_l2_reset_window() -> Result<(), CudaError> {
    let rc = unsafe { ffi::oktin_cuda_l2_reset_window() };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(())
}

/// Pins a contiguous VRAM window in the GPU L2 cache (no-op on pre-Ampere GPUs).
#[cfg(feature = "cuda")]
pub fn cuda_l2_pin_window(buf: &DeviceBuf, hit_ratio: f32) -> Result<(), CudaError> {
    let rc = unsafe { ffi::oktin_cuda_l2_pin_window(buf.as_ptr(), buf.bytes(), hit_ratio) };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(())
}

/// Unpacks Q4_G64 nibbles + BF16 scales into BF16 weights on GPU (branchless mantissa unpack).
#[cfg(feature = "cuda")]
pub fn q4_unpack_magic_bf16(
    packed: &[u8],
    scales_bf16: &[u16],
    rows: usize,
    cols: usize,
) -> Result<Vec<u16>, CudaError> {
    let d_p = DeviceBuf::upload_bytes(packed)?;
    let s_bytes = unsafe {
        std::slice::from_raw_parts(scales_bf16.as_ptr() as *const u8, scales_bf16.len() * 2)
    };
    let d_s = DeviceBuf::upload_bytes(s_bytes)?;
    let out_elems = rows * cols;
    let d_out = DeviceBuf::alloc(out_elems * 2)?;
    let rc = unsafe {
        ffi::oktin_q4_unpack_magic_bf16(
            d_p.as_ptr() as *const u8,
            d_s.as_ptr(),
            d_out.as_ptr(),
            rows as i32,
            cols as i32,
        )
    };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    let rc = unsafe { oktin_cuda_synchronize() };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    let mut out_bytes = vec![0u8; out_elems * 2];
    let rc = unsafe {
        oktin_cuda_memcpy_d2h(
            out_bytes.as_mut_ptr() as *mut c_void,
            d_out.as_ptr(),
            out_bytes.len(),
        )
    };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(out_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

/// Applies in-place Fast-TurboQuant FWHT + Rademacher sign-flip rotation on GPU.
/// Preserves L2 norm and inner products for KV cache quantization.
#[cfg(feature = "cuda")]
pub fn turbo_fwht_rotate_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    seed: u64,
) -> Result<(), CudaError> {
    let raw = unsafe { std::slice::from_raw_parts(vec.as_ptr() as *const u8, vec.len() * 4) };
    let d_v = DeviceBuf::upload_bytes(raw)?;
    let rc = unsafe {
        ffi::oktin_turbo_fwht_rotate_f32(d_v.as_f32_ptr(), num_heads as i32, head_dim as i32, seed)
    };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    let rc = unsafe { oktin_cuda_synchronize() };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    let mut out = vec![0u8; vec.len() * 4];
    let rc =
        unsafe { oktin_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, d_v.as_ptr(), out.len()) };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    for (dst, chunk) in vec.iter_mut().zip(out.as_chunks::<4>().0.iter()) {
        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(())
}

/// Launches fused `TurboBlock32` dequant GQA attention (`head_dim == 32`, online softmax) on GPU.
///
/// # Safety
/// All device pointers (`d_q_rot`, `d_k_blocks`, `d_v_blocks`, `d_out`) must be valid,
/// properly aligned allocations on the active CUDA device covering the requested
/// `seq_len`, `num_heads`, and `num_kv_heads` dimensions.
#[cfg(all(feature = "cuda", feature = "cuda-turbo-block32"))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gqa_attention_kv_turbo_block32(
    d_q_rot: *const f32,
    d_k_blocks: *const c_void,
    d_v_blocks: *const c_void,
    d_out: *mut f32,
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    scale: f32,
) -> Result<(), CudaError> {
    let rc = unsafe {
        ffi::oktin_gqa_attention_kv_turbo_block32(
            d_q_rot,
            d_k_blocks,
            d_v_blocks,
            d_out,
            seq_len as i32,
            num_heads as i32,
            num_kv_heads as i32,
            scale,
        )
    };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(())
}

/// Launches one resident Gated DeltaNet recurrent token step on GPU (`PLAN-005` T4).
///
/// # Safety
/// All device pointers (`d_state`, `d_q`, `d_k`, `d_v`, `d_a_raw`, `d_b_raw`, `d_a_log`,
/// `d_dt_bias`, `d_out`) must be valid, properly aligned allocations on the active CUDA
/// device covering the requested `num_heads` and `head_dim` dimensions.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn deltanet_recurrent_step_resident(
    d_state: *mut f32,
    d_q: *const f32,
    d_k: *const f32,
    d_v: *const f32,
    d_a_raw: *const f32,
    d_b_raw: *const f32,
    d_a_log: *const f32,
    d_dt_bias: *const f32,
    num_heads: usize,
    head_dim: usize,
    d_out: *mut f32,
) -> Result<(), CudaError> {
    let rc = unsafe {
        ffi::oktin_launch_deltanet_recurrent_step_f32(
            d_state,
            d_q,
            d_k,
            d_v,
            d_a_raw,
            d_b_raw,
            d_a_log,
            d_dt_bias,
            num_heads as i32,
            head_dim as i32,
            d_out,
        )
    };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::MultiSeqKvPool;

    #[test]
    fn test_multi_seq_kv_pool_isolation_exhaustion_and_reuse() {
        let mut pool = MultiSeqKvPool::new(2, 4096);
        assert_eq!(pool.max_slots(), 2);
        assert_eq!(pool.active_slots(), 0);

        let s1 = pool.allocate_slot(101).unwrap();
        let s2 = pool.allocate_slot(202).unwrap();
        assert_ne!(s1, s2);
        assert_eq!(pool.allocate_slot(101), Some(s1));
        assert_eq!(pool.slot_offset(101), Some(s1 * 4096));
        assert_eq!(pool.slot_offset(202), Some(s2 * 4096));
        assert_eq!(pool.allocate_slot(303), None);
        assert_eq!(pool.active_slots(), 2);

        assert!(pool.release_slot(101));
        assert!(!pool.release_slot(101));
        assert_eq!(pool.slot_offset(101), None);
        assert_eq!(pool.allocate_slot(303), Some(s1));

        pool.reset_all();
        assert_eq!(pool.active_slots(), 0);
        assert_eq!(pool.slot_offset(202), None);
        assert_eq!(pool.slot_offset(303), None);
    }
}

/// Full-attention KV cache and QSA indexer state pool for Qwen4-MoE (`10` full-attention layers).
#[cfg(feature = "cuda")]
pub struct FullAttnKvPool {
    /// Maps global layer index (`0..num_layers`) -> pool slot (`0..num_full_attn`) or `None`.
    pub layer_to_slot: Vec<Option<usize>>,
    pub k_caches: Vec<DeviceBuf>,
    pub v_caches: Vec<DeviceBuf>,
    pub k_scales: Vec<DeviceBuf>,
    pub v_scales: Vec<DeviceBuf>,
    /// Compressed K-caches `[max_blocks, indexer_head_dim]` in BF16 (`u16`).
    pub indexer_k_comp_bf16: Vec<DeviceBuf>,
    /// Rolling incomplete group K vectors `[compress_ratio, indexer_head_dim]` in f32.
    pub indexer_k_tail_f32: Vec<DeviceBuf>,
    /// Single-element `i32` device counter per full-attention layer.
    pub indexer_tail_len: Vec<DeviceBuf>,
    /// Sorted top-K causal block mask `[max_batch, budget_blocks]` in `i32`.
    pub indexer_topk_mask: Vec<DeviceBuf>,
}

#[cfg(feature = "cuda")]
impl FullAttnKvPool {
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        layer_to_slot: Vec<Option<usize>>,
        max_seq: usize,
        kv_dim: usize,
        num_kv_heads: usize,
        kv_quant: oktin_protocol::KvMode,
        indexer_head_dim: usize,
        compress_ratio: usize,
        budget_blocks: usize,
        max_batch: usize,
    ) -> Result<Self, CudaError> {
        let num_slots = layer_to_slot.iter().flatten().count();
        let (k_bytes, v_bytes, scale_bytes) = match kv_quant {
            oktin_protocol::KvMode::Bf16 => (max_seq * kv_dim * 2, max_seq * kv_dim * 2, 0),
            oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => (
                max_seq * kv_dim,
                max_seq * kv_dim,
                max_seq * num_kv_heads * 4,
            ),
            oktin_protocol::KvMode::K8V4
            | oktin_protocol::KvMode::Turbo
            | oktin_protocol::KvMode::Affine4 => (
                max_seq * kv_dim,
                max_seq * (kv_dim / 2),
                max_seq * num_kv_heads * 4,
            ),
        };
        let cr = compress_ratio.max(1);
        let max_blocks = max_seq.div_ceil(cr).max(1);
        let comp_bytes = max_blocks * indexer_head_dim.max(1) * 2;
        let tail_bytes = cr * indexer_head_dim.max(1) * 4;
        let mask_bytes = max_batch.max(1) * budget_blocks.max(1) * 4;

        let mut k_caches = Vec::with_capacity(num_slots);
        let mut v_caches = Vec::with_capacity(num_slots);
        let mut k_scales = Vec::with_capacity(num_slots);
        let mut v_scales = Vec::with_capacity(num_slots);
        let mut indexer_k_comp_bf16 = Vec::with_capacity(num_slots);
        let mut indexer_k_tail_f32 = Vec::with_capacity(num_slots);
        let mut indexer_tail_len = Vec::with_capacity(num_slots);
        let mut indexer_topk_mask = Vec::with_capacity(num_slots);

        for _ in 0..num_slots {
            k_caches.push(DeviceBuf::alloc(k_bytes.max(64))?);
            v_caches.push(DeviceBuf::alloc(v_bytes.max(64))?);
            if scale_bytes > 0 {
                k_scales.push(DeviceBuf::alloc(scale_bytes)?);
                v_scales.push(DeviceBuf::alloc(scale_bytes)?);
            }
            indexer_k_comp_bf16.push(DeviceBuf::alloc(comp_bytes)?);
            indexer_k_tail_f32.push(DeviceBuf::alloc(tail_bytes)?);
            indexer_tail_len.push(DeviceBuf::alloc(4)?);
            indexer_topk_mask.push(DeviceBuf::alloc(mask_bytes)?);
        }

        Ok(Self {
            layer_to_slot,
            k_caches,
            v_caches,
            k_scales,
            v_scales,
            indexer_k_comp_bf16,
            indexer_k_tail_f32,
            indexer_tail_len,
            indexer_topk_mask,
        })
    }

    pub fn clear_zeroize_async(&mut self, stream: *mut c_void) -> Result<(), CudaError> {
        for buf in self
            .k_caches
            .iter()
            .chain(self.v_caches.iter())
            .chain(self.k_scales.iter())
            .chain(self.v_scales.iter())
            .chain(self.indexer_k_comp_bf16.iter())
            .chain(self.indexer_k_tail_f32.iter())
            .chain(self.indexer_tail_len.iter())
            .chain(self.indexer_topk_mask.iter())
        {
            if buf.bytes() > 0 {
                let rc = unsafe { ffi::oktin_cuda_zero_async(buf.as_ptr(), buf.bytes(), stream) };
                if rc != 0 {
                    return Err(CudaError::KernelError(rc));
                }
            }
        }
        Ok(())
    }
}

/// Gated DeltaNet recurrent + causal conv1d state pool (`30` linear-attention layers in Qwen4-MoE).
#[cfg(feature = "cuda")]
pub struct GdnStatePool {
    /// Maps global layer index (`0..num_layers`) -> GDN slot (`0..num_gdn`) or `None`.
    pub layer_to_slot: Vec<Option<usize>>,
    /// Per-layer `[num_v_heads, k_dim, v_dim]` f32 recurrent state.
    pub recurrent_states: Vec<DeviceBuf>,
    /// Per-layer `[conv_dim, conv_kernel_size - 1]` f32 causal conv1d rolling state.
    pub conv_states: Vec<DeviceBuf>,
}

#[cfg(feature = "cuda")]
impl GdnStatePool {
    pub fn alloc(
        layer_to_slot: Vec<Option<usize>>,
        num_v_heads: usize,
        k_dim: usize,
        v_dim: usize,
        conv_dim: usize,
        conv_kernel_size: usize,
    ) -> Result<Self, CudaError> {
        let num_slots = layer_to_slot.iter().flatten().count();
        let rec_bytes = (num_v_heads * k_dim * v_dim * 4).max(64);
        let conv_bytes = (conv_dim * conv_kernel_size.saturating_sub(1) * 4).max(64);
        let mut recurrent_states = Vec::with_capacity(num_slots);
        let mut conv_states = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            recurrent_states.push(DeviceBuf::alloc(rec_bytes)?);
            conv_states.push(DeviceBuf::alloc(conv_bytes)?);
        }
        Ok(Self {
            layer_to_slot,
            recurrent_states,
            conv_states,
        })
    }

    pub fn clear_zeroize_async(&mut self, stream: *mut c_void) -> Result<(), CudaError> {
        for buf in self.recurrent_states.iter().chain(self.conv_states.iter()) {
            if buf.bytes() > 0 {
                let rc = unsafe { ffi::oktin_cuda_zero_async(buf.as_ptr(), buf.bytes(), stream) };
                if rc != 0 {
                    return Err(CudaError::KernelError(rc));
                }
            }
        }
        Ok(())
    }
}

/// GPU rolling dilated conv1d state and `<= 2 MiB` pinned H2D staging buffer for layer-1 PLE.
#[cfg(feature = "cuda")]
pub struct PleConvStateCuda {
    /// `[hc_count * hidden, (kernel_size - 1) * dilation]` f32 rolling conv1d state.
    pub conv_state: DeviceBuf,
    /// Previous 2 tokens on host for causal n-gram hashing across decode steps.
    pub prev_tokens: [u32; 2],
    pub eos_token_id: u32,
    /// Pinned host staging buffer (`<= PLE_H2D_STAGING_MAX_BYTES = 2 MiB`) for BF16 H2D transfer.
    pub pinned_ple_staging: PinnedHostBuf,
    /// Device receive buffer matching `pinned_ple_staging.bytes()`.
    pub d_ple_emb_bf16: DeviceBuf,
}

#[cfg(feature = "cuda")]
impl PleConvStateCuda {
    pub fn alloc(
        hc_count: usize,
        hidden: usize,
        kernel_size: usize,
        dilation: usize,
        eos_token_id: u32,
        staging_bytes: usize,
    ) -> Result<Self, CudaError> {
        let state_len = kernel_size
            .saturating_sub(1)
            .saturating_mul(dilation)
            .max(1);
        let conv_bytes = (hc_count * hidden * state_len * 4).max(64);
        let clamped_staging = staging_bytes.clamp(hidden.max(32) * 2, PLE_H2D_STAGING_MAX_BYTES);
        Ok(Self {
            conv_state: DeviceBuf::alloc(conv_bytes)?,
            prev_tokens: [eos_token_id, eos_token_id],
            eos_token_id,
            pinned_ple_staging: PinnedHostBuf::alloc(clamped_staging)?,
            d_ple_emb_bf16: DeviceBuf::alloc(clamped_staging)?,
        })
    }

    pub fn clear_zeroize_async(&mut self, stream: *mut c_void) -> Result<(), CudaError> {
        let rc1 = unsafe {
            ffi::oktin_cuda_zero_async(self.conv_state.as_ptr(), self.conv_state.bytes(), stream)
        };
        if rc1 != 0 {
            return Err(CudaError::KernelError(rc1));
        }
        let rc2 = unsafe {
            ffi::oktin_cuda_zero_async(
                self.d_ple_emb_bf16.as_ptr(),
                self.d_ple_emb_bf16.bytes(),
                stream,
            )
        };
        if rc2 != 0 {
            return Err(CudaError::KernelError(rc2));
        }
        self.pinned_ple_staging.zeroize();
        self.prev_tokens = [self.eos_token_id, self.eos_token_id];
        Ok(())
    }
}

/// Transient 4-stream HC and MoE scratch buffers zeroized on `ZdrMode::Strict` session reset.
#[cfg(feature = "cuda")]
pub struct Qwen4ScratchCuda {
    pub max_batch: usize,
    pub hc_count: usize,
    pub hidden: usize,
    pub d_hyper: DeviceBuf,
    pub d_mixed: DeviceBuf,
    pub d_inj_w: DeviceBuf,
    pub d_block_out: DeviceBuf,
    pub d_moe_topk_idx: DeviceBuf,
    pub d_moe_topk_w: DeviceBuf,
    pub d_moe_sorted_tok: DeviceBuf,
    pub d_moe_expert_offsets: DeviceBuf,
    pub d_moe_sorted_w: DeviceBuf,
    pub d_moe_gate_up_scratch_bf16: DeviceBuf,
    pub d_shared_gate: DeviceBuf,
    pub d_shared_up: DeviceBuf,
    pub d_shared_out: DeviceBuf,
    pub d_shared_gate_s: DeviceBuf,
    pub d_gdn_qkv: DeviceBuf,
    pub d_gdn_conv_out: DeviceBuf,
    pub d_gdn_z: DeviceBuf,
    pub d_gdn_a: DeviceBuf,
    pub d_gdn_b: DeviceBuf,
    pub d_gdn_out: DeviceBuf,
    pub d_qsa_qk: DeviceBuf,
    pub d_rope_cos: DeviceBuf,
    pub d_rope_sin: DeviceBuf,
}

#[cfg(feature = "cuda")]
impl Qwen4ScratchCuda {
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        max_batch: usize,
        max_seq: usize,
        hc_count: usize,
        hidden: usize,
        num_experts: usize,
        moe_inter_dim: usize,
        shared_inter_dim: usize,
        indexer_n_heads: usize,
        indexer_head_dim: usize,
        rope_theta: f32,
    ) -> Result<Self, CudaError> {
        let b = max_batch.max(1);
        let top_k = 8usize;
        let total_assign = b * top_k;
        let half_idx = (indexer_head_dim / 2).max(1);
        let mut cos_host = vec![0.0f32; max_seq.max(1) * half_idx];
        let mut sin_host = vec![0.0f32; max_seq.max(1) * half_idx];
        for pos in 0..max_seq.max(1) {
            for i in 0..half_idx {
                let freq =
                    1.0f32 / rope_theta.powf((2.0 * i as f32) / indexer_head_dim.max(2) as f32);
                let ang = (pos as f32) * freq;
                cos_host[pos * half_idx + i] = ang.cos();
                sin_host[pos * half_idx + i] = ang.sin();
            }
        }
        let cos_bytes = unsafe {
            std::slice::from_raw_parts(cos_host.as_ptr() as *const u8, cos_host.len() * 4)
        };
        let sin_bytes = unsafe {
            std::slice::from_raw_parts(sin_host.as_ptr() as *const u8, sin_host.len() * 4)
        };

        Ok(Self {
            max_batch: b,
            hc_count,
            hidden,
            d_hyper: DeviceBuf::alloc((b * hc_count * hidden * 4).max(64))?,
            d_mixed: DeviceBuf::alloc((b * hidden * 4).max(64))?,
            d_inj_w: DeviceBuf::alloc((b * hc_count * 4).max(64))?,
            d_block_out: DeviceBuf::alloc((b * hidden * 4).max(64))?,
            d_moe_topk_idx: DeviceBuf::alloc((total_assign * 4).max(64))?,
            d_moe_topk_w: DeviceBuf::alloc((total_assign * 4).max(64))?,
            d_moe_sorted_tok: DeviceBuf::alloc((total_assign * 4).max(64))?,
            d_moe_expert_offsets: DeviceBuf::alloc(((num_experts + 1) * 4).max(64))?,
            d_moe_sorted_w: DeviceBuf::alloc((total_assign * 4).max(64))?,
            d_moe_gate_up_scratch_bf16: DeviceBuf::alloc(
                (total_assign * moe_inter_dim.max(1) * 2).max(64),
            )?,
            d_shared_gate: DeviceBuf::alloc((b * shared_inter_dim.max(1) * 4).max(64))?,
            d_shared_up: DeviceBuf::alloc((b * shared_inter_dim.max(1) * 4).max(64))?,
            d_shared_out: DeviceBuf::alloc((b * hidden * 4).max(64))?,
            d_shared_gate_s: DeviceBuf::alloc(64)?,
            // Dedicated GDN scratch buffers sized conservatively from hidden/head dimensions.
            d_gdn_qkv: DeviceBuf::alloc((hidden * 6 * 4).max(64))?,
            d_gdn_conv_out: DeviceBuf::alloc((hidden * 6 * 4).max(64))?,
            d_gdn_z: DeviceBuf::alloc((hidden * 4 * 4).max(64))?,
            d_gdn_a: DeviceBuf::alloc((256 * 4).max(64))?,
            d_gdn_b: DeviceBuf::alloc((256 * 4).max(64))?,
            d_gdn_out: DeviceBuf::alloc((hidden * 4 * 4).max(64))?,
            d_qsa_qk: DeviceBuf::alloc(
                (b * (indexer_n_heads + 1) * indexer_head_dim.max(1) * 4).max(64),
            )?,
            d_rope_cos: DeviceBuf::upload_bytes(cos_bytes)?,
            d_rope_sin: DeviceBuf::upload_bytes(sin_bytes)?,
        })
    }

    pub fn clear_zeroize_async(&mut self, stream: *mut c_void) -> Result<(), CudaError> {
        // Zeroize all activation/routing scratch buffers (excluding read-only RoPE cos/sin tables).
        let bufs = [
            &self.d_hyper,
            &self.d_mixed,
            &self.d_inj_w,
            &self.d_block_out,
            &self.d_moe_topk_idx,
            &self.d_moe_topk_w,
            &self.d_moe_sorted_tok,
            &self.d_moe_expert_offsets,
            &self.d_moe_sorted_w,
            &self.d_moe_gate_up_scratch_bf16,
            &self.d_shared_gate,
            &self.d_shared_up,
            &self.d_shared_out,
            &self.d_shared_gate_s,
            &self.d_gdn_qkv,
            &self.d_gdn_conv_out,
            &self.d_gdn_z,
            &self.d_gdn_a,
            &self.d_gdn_b,
            &self.d_gdn_out,
            &self.d_qsa_qk,
        ];
        for buf in bufs {
            if buf.bytes() > 0 {
                let rc = unsafe { ffi::oktin_cuda_zero_async(buf.as_ptr(), buf.bytes(), stream) };
                if rc != 0 {
                    return Err(CudaError::KernelError(rc));
                }
            }
        }
        Ok(())
    }
}

/// Complete hybrid runtime state for Qwen4-MoE on GPU (`FullAttnKvPool` + `GdnStatePool` +
/// `PleConvStateCuda` + `Qwen4ScratchCuda`).
#[cfg(feature = "cuda")]
pub struct Qwen4HybridStateCuda {
    pub full_attn_pool: FullAttnKvPool,
    pub gdn_pool: GdnStatePool,
    pub ple_state: Option<PleConvStateCuda>,
    pub scratch: Qwen4ScratchCuda,
}

#[cfg(feature = "cuda")]
impl Qwen4HybridStateCuda {
    pub fn clear_zeroize_async(&mut self, stream: *mut c_void) -> Result<(), CudaError> {
        self.full_attn_pool.clear_zeroize_async(stream)?;
        self.gdn_pool.clear_zeroize_async(stream)?;
        if let Some(ple) = &mut self.ple_state {
            ple.clear_zeroize_async(stream)?;
        }
        self.scratch.clear_zeroize_async(stream)?;
        Ok(())
    }
}

/// Launches one resident causal depthwise conv1d + SiLU step on GPU (reused from `oktin_kernels.cu`,
/// executes on active `decode_stream()`).
///
/// # Safety
/// All device pointers must be valid allocations covering `conv_dim` and `kernel_size`.
#[cfg(feature = "cuda")]
pub unsafe fn causal_conv1d_silu_resident(
    d_input: *const f32,
    d_conv_state: *mut f32,
    d_weight: *const f32,
    d_bias: *const f32,
    conv_dim: usize,
    kernel_size: usize,
    d_out: *mut f32,
) -> Result<(), CudaError> {
    let rc = unsafe {
        ffi::oktin_launch_causal_conv1d_silu_f32(
            d_input,
            d_conv_state,
            d_weight,
            d_bias,
            conv_dim as i32,
            kernel_size as i32,
            d_out,
        )
    };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(())
}

/// Safe wrapper for `oktin_launch_hc_pre_mix_f32`.
///
/// # Safety
/// All device pointers must be valid on the active CUDA device; `inject_q4`/`inject_s`/`inj_w_out`
/// may be null together for the final `hyper_connection_mixer`.
#[cfg(feature = "cuda")]
#[cfg_attr(not(feature = "qwen4-cuda"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn hc_pre_mix_f32_resident(
    hyper: *const f32,
    hc_norm: *const f32,
    mix_down_q4: *const u8,
    mix_down_s: *const u16,
    mix_up_q4: *const u8,
    mix_up_s: *const u16,
    inject_q4: *const u8,
    inject_s: *const u16,
    mixed_out: *mut f32,
    inj_w_out: *mut f32,
    seq: usize,
    hc_count: usize,
    hidden: usize,
    lowrank: usize,
    eps: f32,
    stream: *mut c_void,
) -> Result<(), CudaError> {
    #[cfg(feature = "qwen4-cuda")]
    {
        let rc = unsafe {
            ffi::oktin_launch_hc_pre_mix_f32(
                hyper,
                hc_norm,
                mix_down_q4,
                mix_down_s,
                mix_up_q4,
                mix_up_s,
                inject_q4,
                inject_s,
                mixed_out,
                inj_w_out,
                seq as i32,
                hc_count as i32,
                hidden as i32,
                lowrank as i32,
                eps,
                stream,
            )
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(feature = "qwen4-cuda"))]
    {
        // Reused to avoid adding a new CudaError variant in the minimal feature-gate commit.
        Err(CudaError::NotCompiledWithCuda)
    }
}

/// Safe wrapper for `oktin_launch_hc_post_inject_f32`.
///
/// # Safety
/// All device pointers must be valid on the active CUDA device.
#[cfg(feature = "cuda")]
#[cfg_attr(not(feature = "qwen4-cuda"), allow(unused_variables))]
pub unsafe fn hc_post_inject_f32_resident(
    hyper: *mut f32,
    block_out: *const f32,
    inj_w: *const f32,
    seq: usize,
    hc_count: usize,
    hidden: usize,
    stream: *mut c_void,
) -> Result<(), CudaError> {
    #[cfg(feature = "qwen4-cuda")]
    {
        let rc = unsafe {
            ffi::oktin_launch_hc_post_inject_f32(
                hyper,
                block_out,
                inj_w,
                seq as i32,
                hc_count as i32,
                hidden as i32,
                stream,
            )
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(feature = "qwen4-cuda"))]
    {
        // Reused to avoid adding a new CudaError variant in the minimal feature-gate commit.
        Err(CudaError::NotCompiledWithCuda)
    }
}

/// Safe wrapper for `oktin_launch_moe_router_topk8_f32`.
///
/// # Safety
/// All device pointers must be valid on the active CUDA device.
#[cfg(feature = "cuda")]
#[cfg_attr(not(feature = "qwen4-cuda"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe_router_topk8_f32_resident(
    hidden: *const f32,
    gate_w_bf16: *const u16,
    topk_idx: *mut i32,
    topk_w: *mut f32,
    seq: usize,
    num_experts: usize,
    hidden_dim: usize,
    norm_topk_prob: bool,
    stream: *mut c_void,
) -> Result<(), CudaError> {
    #[cfg(feature = "qwen4-cuda")]
    {
        let rc = unsafe {
            ffi::oktin_launch_moe_router_topk8_f32(
                hidden,
                gate_w_bf16,
                topk_idx,
                topk_w,
                seq as i32,
                num_experts as i32,
                hidden_dim as i32,
                if norm_topk_prob { 1 } else { 0 },
                stream,
            )
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(feature = "qwen4-cuda"))]
    {
        // Reused to avoid adding a new CudaError variant in the minimal feature-gate commit.
        Err(CudaError::NotCompiledWithCuda)
    }
}

/// Safe wrapper for `oktin_launch_moe_q4_bf16scale_decode_f32`.
///
/// # Safety
/// All device pointers must be valid on the active CUDA device.
#[cfg(feature = "cuda")]
#[cfg_attr(not(feature = "qwen4-cuda"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe_q4_bf16scale_decode_f32_resident(
    x: *const f32,
    gate_up_q4: *const u8,
    gate_up_s: *const u16,
    down_q4: *const u8,
    down_s: *const u16,
    topk_idx: *const i32,
    topk_w: *const f32,
    out: *mut f32,
    num_experts: usize,
    inter_dim: usize,
    hidden_dim: usize,
    stream: *mut c_void,
) -> Result<(), CudaError> {
    #[cfg(feature = "qwen4-cuda")]
    {
        let rc = unsafe {
            ffi::oktin_launch_moe_q4_bf16scale_decode_f32(
                x,
                gate_up_q4,
                gate_up_s,
                down_q4,
                down_s,
                topk_idx,
                topk_w,
                out,
                num_experts as i32,
                inter_dim as i32,
                hidden_dim as i32,
                stream,
            )
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(feature = "qwen4-cuda"))]
    {
        // Reused to avoid adding a new CudaError variant in the minimal feature-gate commit.
        Err(CudaError::NotCompiledWithCuda)
    }
}

/// Safe wrapper for `oktin_launch_moe_q4_bf16scale_prefill_f32`.
///
/// # Safety
/// All device pointers must be valid on the active CUDA device and `out` must be zeroed prior to
/// launch.
#[cfg(feature = "cuda")]
#[cfg_attr(not(feature = "qwen4-cuda"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe_q4_bf16scale_prefill_f32_resident(
    x: *const f32,
    gate_up_q4: *const u8,
    gate_up_s: *const u16,
    down_q4: *const u8,
    down_s: *const u16,
    sorted_tok_idx: *const i32,
    expert_offsets: *const i32,
    sorted_weights: *const f32,
    gate_up_scratch_bf16: *mut u16,
    out: *mut f32,
    seq: usize,
    num_experts: usize,
    total_assignments: usize,
    inter_dim: usize,
    hidden_dim: usize,
    stream: *mut c_void,
) -> Result<(), CudaError> {
    #[cfg(feature = "qwen4-cuda")]
    {
        let rc = unsafe {
            ffi::oktin_launch_moe_q4_bf16scale_prefill_f32(
                x,
                gate_up_q4,
                gate_up_s,
                down_q4,
                down_s,
                sorted_tok_idx,
                expert_offsets,
                sorted_weights,
                gate_up_scratch_bf16,
                out,
                seq as i32,
                num_experts as i32,
                total_assignments as i32,
                inter_dim as i32,
                hidden_dim as i32,
                stream,
            )
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(feature = "qwen4-cuda"))]
    {
        // Reused to avoid adding a new CudaError variant in the minimal feature-gate commit.
        Err(CudaError::NotCompiledWithCuda)
    }
}

/// Safe wrapper for `oktin_launch_ple_gate_dilated_conv_f32`.
///
/// # Safety
/// All device pointers must be valid on the active CUDA device.
#[cfg(feature = "cuda")]
#[cfg_attr(not(feature = "qwen4-cuda"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ple_gate_dilated_conv_f32_resident(
    hyper: *mut f32,
    emb_bf16: *const u16,
    key_proj_q4: *const u8,
    key_proj_s: *const u16,
    val_proj_q4: *const u8,
    val_proj_s: *const u16,
    norm_key: *const f32,
    norm_query: *const f32,
    norm_conv: *const f32,
    conv_w: *const f32,
    conv_state: *mut f32,
    seq: usize,
    hc_count: usize,
    hidden: usize,
    kernel_size: usize,
    dilation: usize,
    eps: f32,
    stream: *mut c_void,
) -> Result<(), CudaError> {
    #[cfg(feature = "qwen4-cuda")]
    {
        let rc = unsafe {
            ffi::oktin_launch_ple_gate_dilated_conv_f32(
                hyper,
                emb_bf16,
                key_proj_q4,
                key_proj_s,
                val_proj_q4,
                val_proj_s,
                norm_key,
                norm_query,
                norm_conv,
                conv_w,
                conv_state,
                seq as i32,
                hc_count as i32,
                hidden as i32,
                kernel_size as i32,
                dilation as i32,
                eps,
                stream,
            )
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(feature = "qwen4-cuda"))]
    {
        // Reused to avoid adding a new CudaError variant in the minimal feature-gate commit.
        Err(CudaError::NotCompiledWithCuda)
    }
}

/// Safe wrapper for `oktin_launch_qsa_indexer_score_and_mask_f32`.
///
/// # Safety
/// All device pointers must be valid on the active CUDA device.
#[cfg(feature = "cuda")]
#[cfg_attr(not(feature = "qwen4-cuda"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn qsa_indexer_score_and_mask_f32_resident(
    q_idx: *const f32,
    k_idx: *const f32,
    q_norm_w: *const f32,
    k_norm_w: *const f32,
    rope_cos: *const f32,
    rope_sin: *const f32,
    k_comp_cache_bf16: *mut u16,
    k_tail_f32: *mut f32,
    tail_len: *mut i32,
    topk_block_mask: *mut i32,
    seq: usize,
    kv_start_pos: usize,
    n_heads: usize,
    head_dim: usize,
    compress_ratio: usize,
    budget_blocks: usize,
    rotary_dim: usize,
    eps: f32,
    stream: *mut c_void,
) -> Result<(), CudaError> {
    #[cfg(feature = "qwen4-cuda")]
    {
        let rc = unsafe {
            ffi::oktin_launch_qsa_indexer_score_and_mask_f32(
                q_idx,
                k_idx,
                q_norm_w,
                k_norm_w,
                rope_cos,
                rope_sin,
                k_comp_cache_bf16,
                k_tail_f32,
                tail_len,
                topk_block_mask,
                seq as i32,
                kv_start_pos as i32,
                n_heads as i32,
                head_dim as i32,
                compress_ratio as i32,
                budget_blocks as i32,
                rotary_dim as i32,
                eps,
                stream,
            )
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(feature = "qwen4-cuda"))]
    {
        // Reused to avoid adding a new CudaError variant in the minimal feature-gate commit.
        Err(CudaError::NotCompiledWithCuda)
    }
}

/// Safe wrapper for `oktin_launch_qwen4_gdn_gated_norm_f32`.
///
/// # Safety
/// All device pointers must be valid on the active CUDA device.
#[cfg(feature = "cuda")]
#[cfg_attr(not(feature = "qwen4-cuda"), allow(unused_variables))]
pub unsafe fn qwen4_gdn_gated_norm_f32_resident(
    y: *mut f32,
    z: *const f32,
    norm_w: *const f32,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
    stream: *mut c_void,
) -> Result<(), CudaError> {
    #[cfg(feature = "qwen4-cuda")]
    {
        let rc = unsafe {
            ffi::oktin_launch_qwen4_gdn_gated_norm_f32(
                y,
                z,
                norm_w,
                num_heads as i32,
                head_dim as i32,
                eps,
                stream,
            )
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(feature = "qwen4-cuda"))]
    {
        // Reused to avoid adding a new CudaError variant in the minimal feature-gate commit.
        Err(CudaError::NotCompiledWithCuda)
    }
}

/// Safe wrapper for `oktin_launch_qwen4_sigmoid_scale_f32`.
///
/// # Safety
/// All device pointers must be valid on the active CUDA device.
#[cfg(feature = "cuda")]
#[cfg_attr(not(feature = "qwen4-cuda"), allow(unused_variables))]
pub unsafe fn qwen4_sigmoid_scale_f32_resident(
    out: *mut f32,
    gate_scalar: *const f32,
    n: usize,
    stream: *mut c_void,
) -> Result<(), CudaError> {
    #[cfg(feature = "qwen4-cuda")]
    {
        let rc = unsafe {
            ffi::oktin_launch_qwen4_sigmoid_scale_f32(out, gate_scalar, n as i32, stream)
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(feature = "qwen4-cuda"))]
    {
        // Reused to avoid adding a new CudaError variant in the minimal feature-gate commit.
        Err(CudaError::NotCompiledWithCuda)
    }
}
