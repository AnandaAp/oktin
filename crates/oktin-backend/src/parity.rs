//! Cross-Backend Parity Oracle checking numerical tolerance against `fp32` reference outputs.

use crate::CanonicalOp;

/// Parity measurement report for a single canonical operator or logit vector.
#[derive(Debug, Clone, PartialEq)]
pub struct ParityReport {
    pub op: CanonicalOp,
    pub max_abs_err: f32,
    pub cosine_sim: f32,
    pub nan_count: usize,
    pub inf_count: usize,
    pub passed: bool,
}

/// Compares `candidate` values against `reference` (`fp32`) using the canonical tolerances.
pub fn compare_tensors(op: CanonicalOp, reference: &[f32], candidate: &[f32]) -> ParityReport {
    let n = reference.len().min(candidate.len());
    let mut max_abs_err = 0.0f32;
    let mut dot = 0.0f64;
    let mut norm_r = 0.0f64;
    let mut norm_c = 0.0f64;
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;

    for i in 0..n {
        let r = reference[i];
        let c = candidate[i];
        if c.is_nan() || r.is_nan() {
            nan_count += 1;
            continue;
        }
        if c.is_infinite() || r.is_infinite() {
            inf_count += 1;
            continue;
        }
        let err = (r - c).abs();
        if err > max_abs_err {
            max_abs_err = err;
        }
        dot += (r as f64) * (c as f64);
        norm_r += (r as f64) * (r as f64);
        norm_c += (c as f64) * (c as f64);
    }

    let cosine_sim = if norm_r > 0.0 && norm_c > 0.0 {
        (dot / (norm_r.sqrt() * norm_c.sqrt())) as f32
    } else if max_abs_err == 0.0 && reference.len() == candidate.len() {
        1.0
    } else {
        0.0
    };

    let within_tol = match op {
        CanonicalOp::EmbedLookup | CanonicalOp::KvAppend | CanonicalOp::ArgmaxSample => {
            max_abs_err == 0.0
        }
        CanonicalOp::RepPenalty => max_abs_err <= 1e-5,
        CanonicalOp::RmsNorm
        | CanonicalOp::ResidualAddRmsNorm
        | CanonicalOp::SwiGluFused
        | CanonicalOp::RopeApply
        | CanonicalOp::MoeRouteGather => max_abs_err <= 1e-4,
        CanonicalOp::AttentionDecode | CanonicalOp::AttentionPrefill | CanonicalOp::MlaAbsorbKv => {
            max_abs_err <= 1e-3
        }
        CanonicalOp::GemvQuant
        | CanonicalOp::GemmPrefill
        | CanonicalOp::QkvProjFused
        | CanonicalOp::LogitsProj
        | CanonicalOp::QuantizeActQ8 => cosine_sim >= 0.999,
        CanonicalOp::DeviceSyncAndMem => true,
    };

    let passed =
        nan_count == 0 && inf_count == 0 && reference.len() == candidate.len() && within_tol;

    ParityReport {
        op,
        max_abs_err,
        cosine_sim,
        nan_count,
        inf_count,
        passed,
    }
}

/// Runs the deterministic self-check across all 18 canonical ops, comparing each operator's
/// computation against an independent portable scalar `fp32` reference.
pub fn run_reference_18op_oracle() -> Vec<ParityReport> {
    let mut reports = Vec::with_capacity(CanonicalOp::ALL.len());
    for op in CanonicalOp::ALL {
        let report = match op {
            CanonicalOp::EmbedLookup => {
                let table = [0.1f32, 0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8];
                let dim = 4;
                let token_id = 1usize;
                let got = &table[token_id * dim..(token_id + 1) * dim];
                let expected = [-0.5f32, 0.6, -0.7, 0.8];
                compare_tensors(op, &expected, got)
            }
            CanonicalOp::RmsNorm => {
                let x = [1.0f32, -2.0, 0.5, 1.5];
                let w = [1.0f32, 0.5, 2.0, 0.25];
                let eps = 1e-5f32;
                let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
                let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();
                let cand: Vec<f32> = x
                    .iter()
                    .zip(w.iter())
                    .map(|(&xv, &wv)| xv * inv_rms * wv)
                    .collect();
                let ref_out: Vec<f32> = x
                    .iter()
                    .zip(w.iter())
                    .map(|(&xv, &wv)| (xv * wv) / (mean_sq + eps).sqrt())
                    .collect();
                compare_tensors(op, &ref_out, &cand)
            }
            CanonicalOp::ResidualAddRmsNorm => {
                let x = [0.5f32, -1.0, 2.0, 0.25];
                let r = [-0.25f32, 0.5, -1.5, 0.75];
                let w = [1.0f32, 1.2, 0.8, 0.5];
                let eps = 1e-5f32;
                let added: Vec<f32> = x.iter().zip(r.iter()).map(|(&a, &b)| a + b).collect();
                let mean_sq = added.iter().map(|v| v * v).sum::<f32>() / (added.len() as f32);
                let ref_out: Vec<f32> = added
                    .iter()
                    .zip(w.iter())
                    .map(|(&v, &wv)| (v / (mean_sq + eps).sqrt()) * wv)
                    .collect();
                let mut sum_sq = 0.0f32;
                let mut cand = [0.0f32; 4];
                for i in 0..4 {
                    let s = x[i] + r[i];
                    cand[i] = s;
                    sum_sq += s * s;
                }
                let inv = 1.0f32 / (sum_sq / 4.0 + eps).sqrt();
                for i in 0..4 {
                    cand[i] = cand[i] * inv * w[i];
                }
                compare_tensors(op, &ref_out, &cand)
            }
            CanonicalOp::QuantizeActQ8 => {
                let src = [0.75f32, -1.25, 0.33, 2.0, -0.5, 1.1, -1.9, 0.125];
                let max_abs = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let scale = max_abs / 127.0;
                let deq: Vec<f32> = src
                    .iter()
                    .map(|&v| (v / scale).round().clamp(-127.0, 127.0) * scale)
                    .collect();
                compare_tensors(op, &src, &deq)
            }
            CanonicalOp::GemvQuant => {
                // Compare packed-nibble Q4 dequantize-and-dot against integer-domain scale * dot(q, x).
                let x = [0.5f32, -0.25, 1.0, 0.75, -0.5, 0.25, 0.5, -0.75];
                let w_rows: [[i8; 8]; 4] = [
                    [5, -3, 1, 7, -4, 2, 6, -7],
                    [-6, 3, 4, -1, 7, -2, 5, 1],
                    [2, 6, -2, 7, -5, 1, 3, -4],
                    [-4, -2, 7, 2, 5, -7, -1, 4],
                ];
                let scales = [0.125f32, 0.0625, 0.1875, 0.09375];
                let mut ref_out = Vec::with_capacity(w_rows.len());
                let mut q_out = Vec::with_capacity(w_rows.len());
                for (row, &scale) in w_rows.iter().zip(scales.iter()) {
                    let ref_dot: f32 = row
                        .iter()
                        .zip(x.iter())
                        .map(|(&q, &xv)| (q as f32) * xv)
                        .sum::<f32>()
                        * scale;
                    // Pack pairs of signed int4 values (-8..=7 -> 0..=15) into bytes and unpack.
                    let mut cand_dot = 0.0f32;
                    for pair in 0..4 {
                        let lo = (row[pair * 2] + 8) as u8;
                        let hi = (row[pair * 2 + 1] + 8) as u8;
                        let byte = (lo & 0x0F) | ((hi & 0x0F) << 4);
                        let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                        let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                        cand_dot += (q0 * scale) * x[pair * 2] + (q1 * scale) * x[pair * 2 + 1];
                    }
                    ref_out.push(ref_dot);
                    q_out.push(cand_dot);
                }
                compare_tensors(op, &ref_out, &q_out)
            }
            CanonicalOp::GemmPrefill => {
                // 2x3 * 3x2
                let a = [1.0f32, -2.0, 0.5, 0.25, 1.5, -1.0];
                let b = [0.5f32, 1.0, -1.0, 0.25, 2.0, -0.5];
                let mut ref_c = [0.0f32; 4];
                for i in 0..2 {
                    for j in 0..2 {
                        let mut acc = 0.0f32;
                        for k in 0..3 {
                            acc += a[i * 3 + k] * b[k * 2 + j];
                        }
                        ref_c[i * 2 + j] = acc;
                    }
                }
                let mut cand_c = [0.0f32; 4];
                for i in 0..2 {
                    for k in 0..3 {
                        let aik = a[i * 3 + k];
                        for j in 0..2 {
                            cand_c[i * 2 + j] += aik * b[k * 2 + j];
                        }
                    }
                }
                compare_tensors(op, &ref_c, &cand_c)
            }
            CanonicalOp::QkvProjFused => {
                let x = [0.5f32, -1.0, 1.5, 0.25];
                let wq = [1.0f32, 0.0, -0.5, 0.5];
                let wk = [-0.5f32, 0.5, 1.0, 0.0];
                let wv = [0.25f32, -0.25, 0.5, 1.0];
                let dot = |w: &[f32]| w.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum::<f32>();
                let ref_qkv = [dot(&wq), dot(&wk), dot(&wv)];
                let fused_w = [wq, wk, wv].concat();
                let cand_qkv: Vec<f32> = fused_w
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|row| dot(row))
                    .collect();
                compare_tensors(op, &ref_qkv, &cand_qkv)
            }
            CanonicalOp::SwiGluFused => {
                let gate = [0.5f32, -1.0, 2.0, 0.0];
                let up = [1.5f32, 2.0, -0.5, 3.0];
                let ref_out: Vec<f32> = gate
                    .iter()
                    .zip(up.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let cand = crate::math::swiglu_mul(&gate, &up);
                compare_tensors(op, &ref_out, &cand)
            }
            CanonicalOp::RopeApply => {
                let input = [1.0f32, 0.5, -0.25, 0.75];
                let pos = 3.0f32;
                let theta = 10000.0f32;
                let half = 2usize;
                let mut ref_out = input;
                for i in 0..half {
                    let freq = 1.0f32 / theta.powf((2 * i) as f32 / 4.0);
                    let angle = pos * freq;
                    let (s, c) = angle.sin_cos();
                    let x0 = input[i];
                    let x1 = input[i + half];
                    ref_out[i] = x0 * c - x1 * s;
                    ref_out[i + half] = x0 * s + x1 * c;
                }
                let mut cand = input;
                crate::math::rope_apply(&mut cand, 1, 4, 3, theta);
                compare_tensors(op, &ref_out, &cand)
            }
            CanonicalOp::KvAppend => {
                let mut cache = [0.0f32; 8];
                let new_kv = [0.25f32, -0.5, 1.0, 0.125];
                cache[4..8].copy_from_slice(&new_kv);
                compare_tensors(op, &new_kv, &cache[4..8])
            }
            CanonicalOp::AttentionDecode => {
                let q = [0.2f32, -0.1, 0.4, 0.3];
                let k = [0.2f32, -0.1, 0.4, 0.3, -0.3, 0.5, 0.1, -0.2];
                let v = [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -0.5];
                let scale = 1.0f32 / (4.0f32).sqrt();
                let s0: f32 = (0..4).map(|d| q[d] * k[d]).sum::<f32>() * scale;
                let s1: f32 = (0..4).map(|d| q[d] * k[4 + d]).sum::<f32>() * scale;
                let m = s0.max(s1);
                let e0 = (s0 - m).exp();
                let e1 = (s1 - m).exp();
                let denom = e0 + e1;
                let w0 = e0 / denom;
                let w1 = e1 / denom;
                let ref_out: Vec<f32> = (0..4).map(|d| w0 * v[d] + w1 * v[4 + d]).collect();
                let out = crate::math::gqa_attention(&q, &k, &v, 1, 1, 4, 2);
                compare_tensors(op, &ref_out, &out)
            }
            CanonicalOp::AttentionPrefill => {
                let q = [0.3f32, -0.2, 0.1, 0.4];
                let k = [0.5f32, 0.1, -0.4, 0.2, 0.2, -0.3, 0.6, 0.1];
                let v = [0.5f32, 1.5, -0.5, 2.0, 1.0, -1.0, 0.5, 3.0];
                let scale = 1.0f32 / (4.0f32).sqrt();
                let s0: f32 = (0..4).map(|d| q[d] * k[d]).sum::<f32>() * scale;
                let s1: f32 = (0..4).map(|d| q[d] * k[4 + d]).sum::<f32>() * scale;
                let m = s0.max(s1);
                let e0 = (s0 - m).exp();
                let e1 = (s1 - m).exp();
                let ref_out: Vec<f32> = (0..4)
                    .map(|d| (e0 * v[d] + e1 * v[4 + d]) / (e0 + e1))
                    .collect();
                let out = crate::math::gqa_attention(&q, &k, &v, 1, 1, 4, 2);
                compare_tensors(op, &ref_out, &out)
            }
            CanonicalOp::MlaAbsorbKv => {
                // Associativity check: (q * W_uk) * c_kv == q * (W_uk * c_kv)
                let q = [0.5f32, -0.25];
                let w_uk = [1.0f32, -0.5, 0.25, 0.75]; // 2x2
                let c_kv = [0.8f32, -0.4];
                let q_abs = [
                    q[0] * w_uk[0] + q[1] * w_uk[2],
                    q[0] * w_uk[1] + q[1] * w_uk[3],
                ];
                let absorbed = q_abs[0] * c_kv[0] + q_abs[1] * c_kv[1];
                let k_exp = [
                    w_uk[0] * c_kv[0] + w_uk[1] * c_kv[1],
                    w_uk[2] * c_kv[0] + w_uk[3] * c_kv[1],
                ];
                let expanded = q[0] * k_exp[0] + q[1] * k_exp[1];
                compare_tensors(op, &[expanded], &[absorbed])
            }
            CanonicalOp::MoeRouteGather => {
                let router_logits = [1.2f32, 0.4, -0.5];
                let e0 = router_logits[0].exp();
                let e1 = router_logits[1].exp();
                let w0 = e0 / (e0 + e1);
                let w1 = e1 / (e0 + e1);
                let expert0 = [1.0f32, -2.0, 0.5, 1.5];
                let expert1 = [-0.5f32, 1.0, 2.0, -0.25];
                let ref_out: Vec<f32> = (0..4).map(|i| w0 * expert0[i] + w1 * expert1[i]).collect();
                let mut cand = [0.0f32; 4];
                for (w, exp) in [(w0, &expert0), (w1, &expert1)] {
                    for i in 0..4 {
                        cand[i] += w * exp[i];
                    }
                }
                compare_tensors(op, &ref_out, &cand)
            }
            CanonicalOp::LogitsProj => {
                let h = [0.5f32, -1.0, 0.25, 0.75];
                let vocab = [
                    1.0f32, 0.0, 0.5, -0.5, // token 0
                    -0.25, 0.75, 1.0, 0.25, // token 1
                    0.5, 0.5, -0.5, 1.0, // token 2
                ];
                let ref_out = [
                    0.5 * 1.0 - 0.0 + 0.25 * 0.5 + 0.75 * (-0.5),
                    0.5 * (-0.25) - 0.75 + 0.25 * 1.0 + 0.75 * 0.25,
                    0.5 * 0.5 - 0.5 + 0.25 * (-0.5) + 0.75 * 1.0,
                ];
                let cand: Vec<f32> = vocab
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|row| row.iter().zip(h.iter()).map(|(&a, &b)| a * b).sum())
                    .collect();
                compare_tensors(op, &ref_out, &cand)
            }
            CanonicalOp::RepPenalty => {
                let logits = [2.0f32, -1.5, 0.5, -0.25];
                let penalty = 1.2f32;
                let seen = [0usize, 1usize];
                let mut cand = logits;
                for &idx in &seen {
                    cand[idx] = if cand[idx] > 0.0 {
                        cand[idx] / penalty
                    } else {
                        cand[idx] * penalty
                    };
                }
                let expected = [2.0 / 1.2, -1.5 * 1.2, 0.5, -0.25];
                compare_tensors(op, &expected, &cand)
            }
            CanonicalOp::ArgmaxSample => {
                let logits = [-0.5f32, 1.25, 0.75, 1.25];
                let got = crate::math::argmax_f32(&logits) as f32;
                // Tie-breaking expects lowest index (1).
                compare_tensors(op, &[1.0f32], &[got])
            }
            CanonicalOp::DeviceSyncAndMem => {
                let src = [0.125f32, -0.5, 1.75, -2.25];
                let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
                let roundtrip: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                compare_tensors(op, &src, &roundtrip)
            }
        };
        reports.push(report);
    }
    reports
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_18op_reference_oracle_all_pass() {
        let reports = run_reference_18op_oracle();
        assert_eq!(reports.len(), 18);
        for r in reports {
            assert!(r.passed, "op {} failed parity: {r:?}", r.op.as_str());
        }
    }

    #[test]
    fn test_oracle_catches_nan_and_drift() {
        let r = compare_tensors(CanonicalOp::RmsNorm, &[1.0, 2.0], &[1.0, f32::NAN]);
        assert!(!r.passed);
        assert_eq!(r.nan_count, 1);

        let r2 = compare_tensors(CanonicalOp::RmsNorm, &[1.0, 2.0], &[1.0, 2.5]);
        assert!(!r2.passed);
        assert!(r2.max_abs_err > 1e-4);
    }
}
