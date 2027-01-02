//! Host-mmap Per-Layer N-gram Embedding (PLE) and dilated depthwise conv1d for Qwen4-MoE.
//!
//! Matches upstream `Qwen4MoeTextNGramEmbedding` and `Qwen4MoeTextPLELayer` in
//! `modeling_qwen4_moe.py`:
//! - Exact `_splitmix64` layer multipliers & prime head vocab sizes (or loaded checkpoint buffers).
//! - Exact `_shift_right_ignore_eos` + `rem_euclid` n-gram hashing (`eos_token_id = 248044`).
//! - Zero-copy host-mmap BF16 row gather via `PleShardStore::row_bf16` decoded with
//!   `u16::from_le_bytes` (safe for byte-aligned SafeTensors offsets).
//! - Unit-offset grouped RMSNorm (`group_size = hidden`), `sqrt(max(|g|, 1e-6)) * sign(g)` gating
//!   (with PyTorch `sign(0.0) == 0.0`), and dilated depthwise causal conv1d (`kernel=4, dilation=3`,
//!   rolling state length `(kernel - 1) * dilation = 9`) with SiLU activation.

use crate::cpu_engine::{HostWeight, PreparedInput};
use oktin_kernels_cpu::bf16_to_f32;
use oktin_kernels_cpu::elem::rmsnorm_unit_offset_grouped_f32;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

#[inline(always)]
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Deterministic layer multipliers matching `_build_layer_multipliers` in `modeling_qwen4_moe.py`.
pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long: u64 = i64::MAX as u64;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index as u64) + 1));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut d = 3usize;
    while d.saturating_mul(d) <= value {
        if value.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

fn find_nth_prime_after(start: usize, count: usize) -> usize {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Deterministic per-head prime vocab sizes and cumulative offsets matching
/// `Qwen4MoeTextNGramEmbedding.__init__`.
pub fn build_ngram_head_tables(
    ngram_vocab_size_base: usize,
    ple_layer_index: usize,
    ngram_heads: usize,
) -> (Vec<i64>, Vec<i64>) {
    let mut sizes = Vec::with_capacity(ngram_heads);
    let mut offsets = Vec::with_capacity(ngram_heads);
    let mut total = 0i64;
    let start = ngram_vocab_size_base.saturating_sub(1);
    for head_idx in 0..ngram_heads {
        let global_head_idx = ple_layer_index * ngram_heads + head_idx;
        let size = find_nth_prime_after(start, global_head_idx + 1) as i64;
        sizes.push(size);
        offsets.push(total);
        total += size;
    }
    (sizes, offsets)
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    if x < -88.0 {
        0.0
    } else {
        x / (1.0 + (-x).exp())
    }
}

#[inline(always)]
fn pytorch_sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Rolling state for one PLE layer: previous 2 tokens for n-gram hashing and dilated depthwise
/// conv1d history (`[hc_hidden * conv_state_len]`, channel-major).
#[derive(Clone, Debug)]
pub struct PleLayerState {
    pub prev_tokens: [u32; 2],
    pub eos_token_id: u32,
    pub conv_state: Vec<f32>,
    pub conv_state_len: usize,
    pub hc_hidden: usize,
}

impl PleLayerState {
    pub fn new(hc_hidden: usize, conv_kernel_size: usize, conv_dilation: usize, eos: u32) -> Self {
        let conv_state_len = conv_kernel_size.saturating_sub(1) * conv_dilation;
        Self {
            prev_tokens: [eos, eos],
            eos_token_id: eos,
            conv_state: vec![0.0f32; hc_hidden * conv_state_len],
            conv_state_len,
            hc_hidden,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.conv_state.len() * 4 + 12
    }

    /// Securely wipes all PLE state for `ZdrMode::Strict` session reset.
    pub fn clear_zeroize(&mut self) {
        oktin_protocol::zeroize_f32(&mut self.conv_state);
        self.prev_tokens = [self.eos_token_id, self.eos_token_id];
    }
}

/// Computes flattened `[seq * ngram_heads]` global row indices for `tokens`, updating
/// `prev_tokens` in place and resetting shift windows across `eos_token_id` exactly like
/// `Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos`.
#[allow(clippy::too_many_arguments)]
pub fn compute_ngram_ids(
    tokens: &[u32],
    prev_tokens: &mut [u32; 2],
    eos_token_id: u32,
    multipliers: &[i64],
    head_vocab_sizes: &[i64],
    head_offsets: &[i64],
    ngram_size: usize,
    heads_per_ngram: usize,
) -> Vec<usize> {
    let seq = tokens.len();
    let ngram_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
    if seq == 0 || ngram_heads == 0 {
        return Vec::new();
    }
    let context_len = ngram_size - 1;
    assert_eq!(context_len, 2, "Qwen4 PLE expects ngram_size == 3");
    assert!(multipliers.len() >= ngram_size);
    assert!(head_vocab_sizes.len() >= ngram_heads);
    assert!(head_offsets.len() >= ngram_heads);

    let mut history = Vec::with_capacity(context_len + seq);
    history.extend_from_slice(prev_tokens);
    history.extend_from_slice(tokens);

    // Update cached context for the next step (last `context_len` tokens of history).
    let hist_len = history.len();
    prev_tokens[0] = history[hist_len - 2];
    prev_tokens[1] = history[hist_len - 1];

    // Segment start per position: any EOS token starts a fresh segment at the next position.
    let mut segment_start = vec![0usize; hist_len];
    let mut cur_start = 0usize;
    for p in 0..hist_len {
        segment_start[p] = cur_start;
        if history[p] == eos_token_id {
            cur_start = p + 1;
        }
    }

    let mut out = Vec::with_capacity(seq * ngram_heads);
    for t in 0..seq {
        let p = context_len + t;
        let seg = segment_start[p];
        let shifted = |s: usize| -> i64 {
            if p >= seg + s && p >= s {
                history[p - s] as i64
            } else {
                eos_token_id as i64
            }
        };
        let t0 = shifted(0);
        for ngram in 2..=ngram_size {
            let mut mixed = t0.wrapping_mul(multipliers[0]);
            for (pos, &mult) in multipliers.iter().enumerate().take(ngram).skip(1) {
                mixed ^= shifted(pos).wrapping_mul(mult);
            }
            let start_idx = (ngram - 2) * heads_per_ngram;
            for h in 0..heads_per_ngram {
                let head = start_idx + h;
                let row = mixed.rem_euclid(head_vocab_sizes[head]) + head_offsets[head];
                out.push(row as usize);
            }
        }
    }
    out
}

/// Host-resident weights and rolling state for one `Qwen4MoeTextPLELayer` (0-indexed layer 1).
pub struct PleLayer {
    pub layer_idx: usize,
    pub hidden: usize,
    pub hc_count: usize,
    pub ple_embed_dim: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel_size: usize,
    pub conv_dilation: usize,
    pub layer_multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub key_proj: HostWeight,
    pub value_proj: HostWeight,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// Depthwise conv1d weights `[hc_hidden, conv_kernel_size]` (row-major by channel).
    pub conv1d_w: Vec<f32>,
    pub state: PleLayerState,
}

impl PleLayer {
    pub fn memory_bytes(&self) -> usize {
        self.key_proj.memory_bytes()
            + self.value_proj.memory_bytes()
            + (self.norm_key.len()
                + self.norm_query.len()
                + self.norm_conv.len()
                + self.conv1d_w.len())
                * 4
            + (self.layer_multipliers.len() + self.head_vocab_sizes.len() + self.head_offsets.len())
                * 8
            + self.state.memory_bytes()
    }

    /// Executes one PLE forward pass over `token_ids` (`seq` tokens) and `hyper`
    /// (`[seq * hc_count * hidden]`), returning the residual delta to add to `hyper`.
    ///
    /// `row_lookup` maps a global n-gram row index to its raw little-endian BF16 slice
    /// (`head_dim_per_ngram * 2` bytes), e.g. via `PleShardStore::row_bf16`.
    #[inline(never)]
    pub fn forward_tokens<'a, F>(
        &mut self,
        hyper: &[f32],
        token_ids: &[u32],
        eps: f32,
        row_lookup: F,
    ) -> Vec<f32>
    where
        F: Fn(usize) -> Option<&'a [u8]>,
    {
        let seq = token_ids.len();
        let hc_hidden = self.hc_count * self.hidden;
        if seq == 0 || hc_hidden == 0 {
            return Vec::new();
        }
        assert_eq!(hyper.len(), seq * hc_hidden);

        let ngram_heads = self.ngram_size.saturating_sub(1) * self.heads_per_ngram;
        let head_dim = self.ple_embed_dim / ngram_heads;
        let ngram_ids = compute_ngram_ids(
            token_ids,
            &mut self.state.prev_tokens,
            self.state.eos_token_id,
            &self.layer_multipliers,
            &self.head_vocab_sizes,
            &self.head_offsets,
            self.ngram_size,
            self.heads_per_ngram,
        );

        let need_proj_prep = self.key_proj.needs_q4_prep() || self.value_proj.needs_q4_prep();
        let mut emb_inputs = Vec::with_capacity(seq);
        for t in 0..seq {
            let mut emb = vec![0.0f32; self.ple_embed_dim];
            for h in 0..ngram_heads {
                let global_row = ngram_ids[t * ngram_heads + h];
                if let Some(raw) = row_lookup(global_row) {
                    let dst = &mut emb[h * head_dim..(h + 1) * head_dim];
                    let lanes = head_dim.min(raw.len() / 2);
                    for i in 0..lanes {
                        let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                        dst[i] = bf16_to_f32(bits);
                    }
                }
            }
            emb_inputs.push(PreparedInput::new_for(emb, need_proj_prep));
        }

        let mut key_raw = vec![0.0f32; seq * hc_hidden];
        let mut val_buf = vec![0.0f32; seq * self.hidden];
        self.key_proj.matmul(&emb_inputs, &mut key_raw);
        self.value_proj.matmul(&emb_inputs, &mut val_buf);

        let mut key_norm = vec![0.0f32; hc_hidden];
        let mut query_norm = vec![0.0f32; hc_hidden];
        let mut gated_val = vec![0.0f32; seq * hc_hidden];
        let mut gated_val_norm = vec![0.0f32; seq * hc_hidden];
        let inv_sqrt_h = 1.0f32 / (self.hidden as f32).sqrt();

        for t in 0..seq {
            let h_off = t * hc_hidden;
            let v_tok = &val_buf[t * self.hidden..(t + 1) * self.hidden];
            rmsnorm_unit_offset_grouped_f32(
                &mut key_norm,
                &key_raw[h_off..h_off + hc_hidden],
                &self.norm_key,
                self.hidden,
                eps,
            );
            rmsnorm_unit_offset_grouped_f32(
                &mut query_norm,
                &hyper[h_off..h_off + hc_hidden],
                &self.norm_query,
                self.hidden,
                eps,
            );
            let gv_tok = &mut gated_val[h_off..h_off + hc_hidden];
            for c in 0..self.hc_count {
                let c_off = c * self.hidden;
                let mut dot = 0.0f32;
                for d in 0..self.hidden {
                    dot += key_norm[c_off + d] * query_norm[c_off + d];
                }
                let g = dot * inv_sqrt_h;
                let g_scaled = g.abs().max(1e-6).sqrt() * pytorch_sign(g);
                let gate = sigmoid(g_scaled);
                for d in 0..self.hidden {
                    gv_tok[c_off + d] = gate * v_tok[d];
                }
            }
            rmsnorm_unit_offset_grouped_f32(
                &mut gated_val_norm[h_off..h_off + hc_hidden],
                gv_tok,
                &self.norm_conv,
                self.hidden,
                eps,
            );
        }

        // Dilated depthwise causal conv1d + SiLU with rolling state update.
        let k = self.conv_kernel_size;
        let dil = self.conv_dilation;
        let state_len = self.state.conv_state_len;
        let mut out = gated_val;

        for ch in 0..hc_hidden {
            let st_base = ch * state_len;
            let w_base = ch * k;
            // Build contiguous channel history [state_len + seq] for exact prefill/decode parity.
            let mut series = Vec::with_capacity(state_len + seq);
            series.extend_from_slice(&self.state.conv_state[st_base..st_base + state_len]);
            for t in 0..seq {
                series.push(gated_val_norm[t * hc_hidden + ch]);
            }
            for t in 0..seq {
                let cur = state_len + t;
                let mut acc = 0.0f32;
                for tap in 0..k {
                    // Causal dilated tap: kernel[0] is oldest (cur - (k - 1) * dil),
                    // kernel[k - 1] is current (cur).
                    let back = (k - 1 - tap) * dil;
                    acc += series[cur - back] * self.conv1d_w[w_base + tap];
                }
                out[t * hc_hidden + ch] += silu(acc);
            }
            // Persist the last `state_len` inputs for subsequent decode steps.
            let keep_start = series.len() - state_len;
            self.state.conv_state[st_base..st_base + state_len]
                .copy_from_slice(&series[keep_start..]);
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    #[test]
    fn test_ple_ngram_hash_conv_and_zdr_zeroize() {
        let eos = 248_044u32;
        let ngram_size = 3usize;
        let heads_per_ngram = 4usize;
        let ngram_heads = (ngram_size - 1) * heads_per_ngram;
        let mults = build_layer_multipliers(248_320, ngram_size, 0, 42);
        let (sizes, offsets) = build_ngram_head_tables(100, 0, ngram_heads);
        assert_eq!(mults.len(), 3);
        assert_eq!(sizes.len(), ngram_heads);
        assert_eq!(offsets.len(), ngram_heads);

        // Verify EOS resets shift window and step-by-step decode matches full prefill.
        let tokens = [10u32, 20, eos, 30, 40, 50];
        let mut prev_prefill = [eos, eos];
        let ids_prefill = compute_ngram_ids(
            &tokens,
            &mut prev_prefill,
            eos,
            &mults,
            &sizes,
            &offsets,
            ngram_size,
            heads_per_ngram,
        );
        let mut prev_step = [eos, eos];
        let mut ids_step = Vec::new();
        for &tok in &tokens {
            ids_step.extend(compute_ngram_ids(
                &[tok],
                &mut prev_step,
                eos,
                &mults,
                &sizes,
                &offsets,
                ngram_size,
                heads_per_ngram,
            ));
        }
        assert_eq!(ids_prefill, ids_step);
        assert_eq!(prev_prefill, [40, 50]);
        assert_eq!(prev_step, [40, 50]);

        // Verify full PleLayer forward (prefill vs step-by-step decode) + ZDR zeroize.
        let hc_count = 4usize;
        let hidden = 4usize;
        let hc_hidden = hc_count * hidden;
        let head_dim = 2usize;
        let ple_embed_dim = ngram_heads * head_dim;
        let conv_k = 4usize;
        let conv_dil = 3usize;

        let total_rows = (*offsets.last().unwrap() + *sizes.last().unwrap()) as usize;
        let mut table_bytes = Vec::with_capacity(total_rows * head_dim * 2);
        for r in 0..total_rows {
            for d in 0..head_dim {
                let v = (((r * 3 + d) % 11) as f32 - 5.0) * 0.1;
                let bits = (v.to_bits() >> 16) as u16;
                table_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let lookup = |row: usize| -> Option<&[u8]> {
            let off = row * head_dim * 2;
            table_bytes.get(off..off + head_dim * 2)
        };

        let key_w: Vec<f32> = (0..hc_hidden * ple_embed_dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        let val_w: Vec<f32> = (0..hidden * ple_embed_dim)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.05)
            .collect();
        let conv_w: Vec<f32> = (0..hc_hidden * conv_k)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.04)
            .collect();

        let make_layer = || PleLayer {
            layer_idx: 1,
            hidden,
            hc_count,
            ple_embed_dim,
            ngram_size,
            heads_per_ngram,
            conv_kernel_size: conv_k,
            conv_dilation: conv_dil,
            layer_multipliers: mults.clone(),
            head_vocab_sizes: sizes.clone(),
            head_offsets: offsets.clone(),
            key_proj: HostWeight::from_bf16(&bf16_bytes(&key_w), hc_hidden, ple_embed_dim, false),
            value_proj: HostWeight::from_bf16(&bf16_bytes(&val_w), hidden, ple_embed_dim, false),
            norm_key: vec![0.05f32; hc_hidden],
            norm_query: vec![-0.02f32; hc_hidden],
            norm_conv: vec![0.03f32; hc_hidden],
            conv1d_w: conv_w.clone(),
            state: PleLayerState::new(hc_hidden, conv_k, conv_dil, eos),
        };

        let hyper: Vec<f32> = (0..tokens.len() * hc_hidden)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();

        let mut layer_prefill = make_layer();
        let out_prefill = layer_prefill.forward_tokens(&hyper, &tokens, 1e-6, lookup);

        let mut layer_step = make_layer();
        let mut out_step = Vec::with_capacity(out_prefill.len());
        for (t, &tok) in tokens.iter().enumerate() {
            let h_slice = &hyper[t * hc_hidden..(t + 1) * hc_hidden];
            out_step.extend(layer_step.forward_tokens(h_slice, &[tok], 1e-6, lookup));
        }

        assert_eq!(out_prefill.len(), out_step.len());
        for i in 0..out_prefill.len() {
            assert!(
                (out_prefill[i] - out_step[i]).abs() < 1e-5,
                "PLE prefill vs decode mismatch at {i}: {} vs {}",
                out_prefill[i],
                out_step[i]
            );
        }

        // Verify ZDR strict clear_zeroize wipes conv_state and resets prev_tokens.
        assert!(layer_step.state.conv_state.iter().any(|&v| v != 0.0));
        layer_step.state.clear_zeroize();
        assert!(layer_step.state.conv_state.iter().all(|&v| v == 0.0));
        assert_eq!(layer_step.state.prev_tokens, [eos, eos]);
    }
}
