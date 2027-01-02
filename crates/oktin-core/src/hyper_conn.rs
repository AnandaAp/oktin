//! 4-stream Hyper-Connections (`Qwen4MoeTextGatedResidual`) for Qwen4-MoE.
//!
//! Matches upstream `modeling_qwen4_moe.py`:
//! - Entry: `hyper = embed.repeat_last_dim(hc_count)` (`[seq, hc_count * hidden]`).
//! - Pre-block:
//!   - `h_norm = rmsnorm_unit_offset_grouped(hyper, hc_norm, group_size=hidden, eps)`
//!   - `mix_w = sigmoid(linear(silu(linear(h_norm, mix_down) / hc_count), mix_up))`
//!   - `mixed_in = mean_over_streams(mix_w * h_norm.view(seq, hc_count, hidden))`
//!   - `inj_w = 2.0 * sigmoid(linear(h_norm, block_inject) / hc_count)` (when `block_inject` is present)
//! - Post-block: `hyper[s, c, d] += block_out[s, d] * inj_w[s, c]`.
//! - Final collapse (`hyper_connection_mixer`, `block_inject = None`): returns `mixed_in` directly.

use crate::cpu_engine::{HostWeight, PreparedInput};
use oktin_kernels_cpu::elem::rmsnorm_unit_offset_grouped_f32;

/// Host-resident weights for one `Qwen4MoeTextGatedResidual` block.
pub struct HyperConnWeights {
    pub hc_count: usize,
    pub hidden: usize,
    pub hc_norm: Vec<f32>,
    pub mix_down: HostWeight,
    pub mix_up: HostWeight,
    pub block_inject: Option<HostWeight>,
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

/// Initializes a `[seq, hc_count * hidden]` hyper-connection buffer by repeating each token's
/// `[hidden]` embedding `hc_count` times along the last dimension.
pub fn init_hyper_streams(embed: &[f32], hc_count: usize, hidden: usize) -> Vec<f32> {
    if hidden == 0 || hc_count == 0 {
        return Vec::new();
    }
    let seq = embed.len() / hidden;
    let hc_hidden = hc_count * hidden;
    let mut hyper = vec![0.0f32; seq * hc_hidden];
    for s in 0..seq {
        let src = &embed[s * hidden..(s + 1) * hidden];
        let dst_tok = &mut hyper[s * hc_hidden..(s + 1) * hc_hidden];
        for c in 0..hc_count {
            dst_tok[c * hidden..(c + 1) * hidden].copy_from_slice(src);
        }
    }
    hyper
}

/// Adds `block_out[s, d] * inj_w[s, c]` into `hyper[s, c, d]` for every token `s` and stream `c`.
pub fn post_block_inject(
    hyper: &mut [f32],
    block_out: &[f32],
    inj_w: &[f32],
    hc_count: usize,
    hidden: usize,
) {
    if hidden == 0 || hc_count == 0 {
        return;
    }
    let hc_hidden = hc_count * hidden;
    let seq = hyper.len() / hc_hidden;
    assert_eq!(block_out.len(), seq * hidden);
    assert_eq!(inj_w.len(), seq * hc_count);
    for s in 0..seq {
        let b = &block_out[s * hidden..(s + 1) * hidden];
        let w = &inj_w[s * hc_count..(s + 1) * hc_count];
        let h_tok = &mut hyper[s * hc_hidden..(s + 1) * hc_hidden];
        for c in 0..hc_count {
            let scale = w[c];
            let stream = &mut h_tok[c * hidden..(c + 1) * hidden];
            for d in 0..hidden {
                stream[d] += b[d] * scale;
            }
        }
    }
}

impl HyperConnWeights {
    pub fn memory_bytes(&self) -> usize {
        self.hc_norm.len() * 4
            + self.mix_down.memory_bytes()
            + self.mix_up.memory_bytes()
            + self
                .block_inject
                .as_ref()
                .map_or(0, HostWeight::memory_bytes)
    }

    /// Executes the pre-block mix (or final collapse when `block_inject` is `None`).
    ///
    /// Returns `(mixed_in [seq * hidden], optional inj_w [seq * hc_count])`.
    pub fn pre_block_mix(&self, hyper: &[f32], eps: f32) -> (Vec<f32>, Option<Vec<f32>>) {
        let hc_hidden = self.hc_count * self.hidden;
        assert!(hc_hidden > 0 && hyper.len().is_multiple_of(hc_hidden));
        let seq = hyper.len() / hc_hidden;
        if seq == 0 {
            return (Vec::new(), self.block_inject.as_ref().map(|_| Vec::new()));
        }

        let inv_hc = 1.0f32 / (self.hc_count as f32);
        let need_down_prep = self.mix_down.needs_q4_prep()
            || self
                .block_inject
                .as_ref()
                .is_some_and(HostWeight::needs_q4_prep);
        let need_up_prep = self.mix_up.needs_q4_prep();

        let mut h_norm = vec![0.0f32; seq * hc_hidden];
        let mut h_norm_inputs = Vec::with_capacity(seq);
        for s in 0..seq {
            let src = &hyper[s * hc_hidden..(s + 1) * hc_hidden];
            let dst = &mut h_norm[s * hc_hidden..(s + 1) * hc_hidden];
            rmsnorm_unit_offset_grouped_f32(dst, src, &self.hc_norm, self.hidden, eps);
            h_norm_inputs.push(PreparedInput::new_for(dst.to_vec(), need_down_prep));
        }

        let lowrank = self.mix_down.out_dim();
        let mut down_buf = vec![0.0f32; seq * lowrank];
        self.mix_down.matmul(&h_norm_inputs, &mut down_buf);
        let mut down_inputs = Vec::with_capacity(seq);
        for s in 0..seq {
            let row: Vec<f32> = down_buf[s * lowrank..(s + 1) * lowrank]
                .iter()
                .map(|&v| silu(v * inv_hc))
                .collect();
            down_inputs.push(PreparedInput::new_for(row, need_up_prep));
        }

        let mut up_buf = vec![0.0f32; seq * hc_hidden];
        self.mix_up.matmul(&down_inputs, &mut up_buf);

        let mut mixed_in = vec![0.0f32; seq * self.hidden];
        for s in 0..seq {
            let hn = &h_norm[s * hc_hidden..(s + 1) * hc_hidden];
            let up = &up_buf[s * hc_hidden..(s + 1) * hc_hidden];
            let out = &mut mixed_in[s * self.hidden..(s + 1) * self.hidden];
            for c in 0..self.hc_count {
                let off = c * self.hidden;
                for d in 0..self.hidden {
                    out[d] += sigmoid(up[off + d]) * hn[off + d];
                }
            }
            for o in out.iter_mut() {
                *o *= inv_hc;
            }
        }

        let inj_w = self.block_inject.as_ref().map(|inject_w| {
            let mut inj = vec![0.0f32; seq * self.hc_count];
            inject_w.matmul(&h_norm_inputs, &mut inj);
            for v in &mut inj {
                *v = 2.0 * sigmoid(*v * inv_hc);
            }
            inj
        });

        (mixed_in, inj_w)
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

    fn bf16_round(v: f32) -> f32 {
        f32::from_bits(v.to_bits() & 0xFFFF_0000)
    }

    #[test]
    fn test_hyper_conn_4stream_pytorch_parity() {
        let hc_count = 4usize;
        let hidden = 8usize;
        let hc_hidden = hc_count * hidden;
        let lowrank = 4usize;
        let seq = 2usize;
        let eps = 1e-6f32;

        let embed: Vec<f32> = (0..seq * hidden)
            .map(|i| (i as f32) * 0.125 - 0.5)
            .collect();
        let mut hyper = init_hyper_streams(&embed, hc_count, hidden);
        assert_eq!(hyper.len(), seq * hc_hidden);
        // Perturb each stream slightly so streams are distinct.
        for s in 0..seq {
            for c in 0..hc_count {
                for d in 0..hidden {
                    hyper[s * hc_hidden + c * hidden + d] += (c as f32) * 0.25;
                }
            }
        }

        let hc_norm: Vec<f32> = (0..hc_hidden).map(|i| (i as f32) * 0.01 - 0.1).collect();
        let mix_down_f: Vec<f32> = (0..lowrank * hc_hidden)
            .map(|i| bf16_round(((i % 7) as f32 - 3.0) * 0.1))
            .collect();
        let mix_up_f: Vec<f32> = (0..hc_hidden * lowrank)
            .map(|i| bf16_round(((i % 5) as f32 - 2.0) * 0.15))
            .collect();
        let inj_f: Vec<f32> = (0..hc_count * hc_hidden)
            .map(|i| bf16_round(((i % 9) as f32 - 4.0) * 0.05))
            .collect();

        let hc = HyperConnWeights {
            hc_count,
            hidden,
            hc_norm: hc_norm.clone(),
            mix_down: HostWeight::from_bf16(&bf16_bytes(&mix_down_f), lowrank, hc_hidden, false),
            mix_up: HostWeight::from_bf16(&bf16_bytes(&mix_up_f), hc_hidden, lowrank, false),
            block_inject: Some(HostWeight::from_bf16(
                &bf16_bytes(&inj_f),
                hc_count,
                hc_hidden,
                false,
            )),
        };

        let (mixed, inj_opt) = hc.pre_block_mix(&hyper, eps);
        let inj = inj_opt.expect("inj_w present when block_inject is Some");
        assert_eq!(mixed.len(), seq * hidden);
        assert_eq!(inj.len(), seq * hc_count);

        // Reference f64 computation matching Qwen4MoeTextGatedResidual verbatim.
        for s in 0..seq {
            let mut hn = vec![0.0f64; hc_hidden];
            for c in 0..hc_count {
                let base = s * hc_hidden + c * hidden;
                let mean_sq: f64 = hyper[base..base + hidden]
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    / (hidden as f64);
                let inv = 1.0 / (mean_sq + eps as f64).sqrt();
                for d in 0..hidden {
                    let idx = c * hidden + d;
                    hn[idx] = (hyper[base + d] as f64) * inv * (1.0 + hc_norm[idx] as f64);
                }
            }
            let mut down = vec![0.0f64; lowrank];
            for r in 0..lowrank {
                let dot: f64 = (0..hc_hidden)
                    .map(|k| (mix_down_f[r * hc_hidden + k] as f64) * hn[k])
                    .sum();
                let x = dot / (hc_count as f64);
                down[r] = x / (1.0 + (-x).exp());
            }
            let mut ref_mixed = vec![0.0f64; hidden];
            for c in 0..hc_count {
                for (d, dst) in ref_mixed.iter_mut().enumerate().take(hidden) {
                    let r = c * hidden + d;
                    let dot: f64 = (0..lowrank)
                        .map(|k| (mix_up_f[r * lowrank + k] as f64) * down[k])
                        .sum();
                    let w = 1.0 / (1.0 + (-dot).exp());
                    *dst += w * hn[r];
                }
            }
            for d in 0..hidden {
                let got = mixed[s * hidden + d] as f64;
                let exp = ref_mixed[d] / (hc_count as f64);
                assert!(
                    (got - exp).abs() < 1e-5,
                    "mixed mismatch at ({s},{d}): got {got}, exp {exp}"
                );
            }
            for c in 0..hc_count {
                let dot: f64 = (0..hc_hidden)
                    .map(|k| (inj_f[c * hc_hidden + k] as f64) * hn[k])
                    .sum();
                let x = dot / (hc_count as f64);
                let exp = 2.0 / (1.0 + (-x).exp());
                let got = inj[s * hc_count + c] as f64;
                assert!(
                    (got - exp).abs() < 1e-5,
                    "inj mismatch at ({s},{c}): got {got}, exp {exp}"
                );
            }
        }

        // Verify post_block_inject and final mixer (use_combine = false).
        let before = hyper.clone();
        let block_out: Vec<f32> = (0..seq * hidden).map(|i| (i as f32) * 0.1 + 0.5).collect();
        post_block_inject(&mut hyper, &block_out, &inj, hc_count, hidden);
        for s in 0..seq {
            for c in 0..hc_count {
                for d in 0..hidden {
                    let idx = s * hc_hidden + c * hidden + d;
                    let expected = before[idx] + block_out[s * hidden + d] * inj[s * hc_count + c];
                    assert!((hyper[idx] - expected).abs() < 1e-6);
                }
            }
        }

        let final_mixer = HyperConnWeights {
            hc_count,
            hidden,
            hc_norm,
            mix_down: HostWeight::from_bf16(&bf16_bytes(&mix_down_f), lowrank, hc_hidden, false),
            mix_up: HostWeight::from_bf16(&bf16_bytes(&mix_up_f), hc_hidden, lowrank, false),
            block_inject: None,
        };
        let (collapsed, no_inj) = final_mixer.pre_block_mix(&hyper, eps);
        assert_eq!(collapsed.len(), seq * hidden);
        assert!(no_inj.is_none());
    }
}
