# FlashDecoding Split-K & Fast Model Loading Design Plan

- **Base Commit:** `perf/all-combined` @ `ba62087`
- **Status:** Revised after EGM Goldfish Round 1 (`egm-design` + `egm-codebase-details`); **no code changes in this branch**
- **Targets:**
  1. Long-context single-token decode attention (`k8v4`, `q8`) on CUDA.
  2. Cold and warm model loading latency on both CUDA (VRAM) and CPU (RAM).
  3. Preserve the `1.800 MiB` Linux CUDA stripped binary ceiling (`ba62087` `sm_80` = `1,828,040 B`, `58.0 KiB` headroom) and `1.400 MiB` CPU ceiling.

---

## 1. Evidence Baseline (Measured)

| Hardware | Model / Context | Metric | Measured | Bottleneck |
| :--- | :--- | :--- | ---: | :--- |
| A100-SXM4-40GB (`sm_80`, `108` SMs, `12` vCPU) | `Qwen3-14B` `Q4_G64`, short (`ctx=2048`, `bf16`) | Decode | `95.66 tok/s` | Weight bandwidth (`~3.22×` vs T4) |
| A100-SXM4-40GB (`sm_80`, `108` SMs) | `Qwen3-14B` `Q4_G64`, `10,386` tok (`ctx=20480`, `k8v4`) | Prefill TTFT | `20.98 s` | Compute (`4.78×` vs T4) |
| A100-SXM4-40GB (`sm_80`, `108` SMs) | `Qwen3-14B` `Q4_G64`, `10,386` tok (`ctx=20480`, `k8v4`) | Decode | **`15.94 tok/s`** | **Occupancy-bound** (`+28.9%` vs T4 `12.37 tok/s`) |
| Tesla T4 (`sm_75`, `40` SMs, `2` vCPU) | `Qwen3-1.7B` `Q4_G64`, `20,352` tok (`ctx=20480`) | Prefill TTFT | `bf16` `432.8 s` vs `q8` `63.0 s` / `k8v4` `64.8 s` | `bf16` lacks `hd128` tiled multi-query kernel |
| A100 (`12` vCPU) / T4 (`2` vCPU) | `Qwen3-14B` (`29 GB` BF16 → `7.8 GB` `Q4_G64`) | Cold Load | `45.0 s` / `211.0 s` | Serial read → scalar-inner-loop quantize → sync upload → sync cache write |
| A100 / T4 | `Qwen3-14B` (`.oktin` cache present) | Warm Load | `2.24 s` / `31.8 s` | Sync pageable `cudaMemcpy` tensor-by-tensor + disk overlay read |

---

## 2. Workstream A — FlashDecoding (Split-K) for Long-Context Single-Token Decode

### 2.1 Root Cause in Current Code
Every single-token CUDA decode attention launcher in `crates/oktin-cuda/kernels/oktin_kernels.cu` launches exactly `num_heads` blocks (`1` CTA per Q head):
- `oktin_gqa_attention_kv_k8v4_g` (`oktin_kernels.cu:4839`) and `oktin_gqa_attention_kv_k8v4_q8_g` (`oktin_kernels.cu:4865`): `<<<num_heads, 256>>>`
- `oktin_gqa_attention_kv_q8_g` (`oktin_kernels.cu:3865`) and `oktin_gqa_attention_kv_q8_q8_g` (`oktin_kernels.cu:3891`): `<<<num_heads, 256>>>`
- `oktin_gqa_attention_kv_bf16_g` (`oktin_kernels.cu:1810`) and `oktin_gqa_attention_kv_bf16_q8_g` (`oktin_kernels.cu:2002`): `<<<num_heads, 256>>>`

On A100 (`108` SMs) running `Qwen3-14B` (`num_heads = 40`), **`68` SMs (`63%`) stay idle** during attention decode while `40` blocks sequentially scan `10,386` KV positions. On T4 (`40` SMs) running `Qwen3-1.7B` (`num_heads = 16`), **`24` SMs (`60%`) stay idle** scanning `20,352` positions.

### 2.2 Proposed Two-Stage Split-K Design
Use a fixed upper bound `MAX_SPLIT_K = 16` with a reusable per-engine workspace (single-decode-stream invariant on `ResidentCudaEngine`):

1. **Partitioning & Stage 1 (`kernel_gqa_attention_kv_splitk_hd128`):**
   - Grid: `dim3(num_heads, split_k)` (runtime grid dimension fixed per captured CUDA Graph), block: `256` threads (`8` warps).
   - Tile-aligned KV partition:
     - `chunk = max(32, round_up(div_ceil(seq_len, split_k), 32))`
     - `t_begin = s * chunk`, `t_end = min(seq_len, t_begin + chunk)`.
   - **Empty-split safety:** if `t_begin >= seq_len`, unconditionally write `d_split_l[h, s] = 0.0f` and `d_split_m[h, s] = -1e30f` (lane `0` / warp `0`) before returning so Stage 2 never reads stale workspace data from a previous request.
   - Reuses the existing `hd128` `char4` / `uint32_t` (4 B) vectorized inner loop and online softmax (`m_s`, `l_s`, `acc_s[128]`).
   - **`k8v4` hoisted `-8.0f` bias correctness:** in `IS_K8V4`, `kernel_gqa_attention_kv_hd128_g_impl` (`oktin_kernels.cu:3730-3820`) reads raw unsigned nibbles `[0, 15]` and accumulates `sum_wv_s` to subtract `8.0f * sum_wv_s` at reduction. Stage 1 **must fold `acc_s[d] -= 8.0f * sum_wv_s` before writing `d_split_acc`** (exact by linearity of `alpha_s` rescaling, zero extra `sum_wv` buffer needed).
   - Reusable workspace on `ResidentCudaEngine`:
     - `d_split_acc`: `[num_heads, MAX_SPLIT_K, 128]` `float`
     - `d_split_m`: `[num_heads, MAX_SPLIT_K]` `float`
     - `d_split_l`: `[num_heads, MAX_SPLIT_K]` `float`
     - Total scratch for `Qwen3-14B` (`num_heads = 40`, `MAX_SPLIT_K = 16`): `40 * 16 * (128 + 2) * 4 B = 332,800 B = 325.0 KiB`.

2. **Stage 2 (`kernel_gqa_attention_kv_splitk_reduce`):**
   - Grid: `num_heads`, block: `128` threads (`4` warps, `1` thread per `head_dim` lane).
   - Computes `g_max = max_s(m_s)` across splits with `l_s > 0`, rescales `alpha_s = __expf(m_s - g_max)`, accumulates `g_sum` and `g_acc`, and preserves the `(g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f` guard (`oktin_kernels.cu:4825`) so empty inputs cannot produce `NaN`.
   - **Q8 epilogue fusion contract (verified):** `oktin_attn_pack_q8_g64` (`oktin_kernels.cu:1836-1896`) requires `groups_per_head = head_dim >> 6` warps (`2` warps for `head_dim == 128`), so running it inside Stage 2 (`128` threads = `4` warps) with shared scratch `s_out[128]` is safe.

3. **Dispatch Policy & Dual CUDA Graph Buckets:**
   - Gate Split-K behind `head_dim == 128`, aligned pointers, and `SPLITK_MIN_SEQ = 1024`.
   - Because `ResidentCudaEngine` (`crates/oktin-cuda/src/resident/mod.rs:84-90`, `graphs.rs:95-115`) currently holds a single captured decode graph per engine and bakes grid dimensions at capture time, **use two captured graph buckets** when `cfg.max_seq >= SPLITK_MIN_SEQ` and Split-K is beneficial (`num_heads < sm_count * 2`):
     - **Short bucket (`seq_len < SPLITK_MIN_SEQ`):** `split_k = 1` (existing single-CTA kernel, zero Stage 2 overhead, zero short-context regression).
     - **Long bucket (`seq_len >= SPLITK_MIN_SEQ`):** fixed `split_k` chosen for the device/head count (benchmark `split_k = 2, 4, 5, 6, 8` on A100 to avoid sparse tail waves; e.g., `40` heads × `split_k = 5` = `200` CTAs vs `6` = `240` CTAs / `2.22` waves on `108` SMs).
   - On small GPUs where `num_heads >= sm_count * 2` (e.g., MX130 `3` SMs, `16` heads), capture only the `split_k = 1` bucket.
   - Scope PR 1 to **`k8v4` and `q8`** (`hd128` template parameter). Keep `bf16` `hd128` prefill/decode tiling in a separate follow-up PR.

### 2.3 Correctness & Parity Plan
- Live GPU parity tests comparing Split-K (`split_k = 2, 4, 8, 16`, including uneven tails where `t_begin >= seq_len` for trailing splits, stale-buffer pre-poisoning, and `k8v4` bias folding) against single-CTA `hd128` kernels and CPU reference (`max_abs < 1e-4`, `cos_sim > 0.99999`).
- Separate verification of the T4 `q8` `20,352`-tok output looping anomaly seen earlier.

### 2.4 Realistic Impact & Binary Size Budget
- **Expected A100 `10,386`-tok `k8v4` decode:** non-attention weight bandwidth consumes `~10.5 ms/tok` (`95.66 tok/s` ceiling), leaving `~52.2 ms/tok` in attention at `15.94 tok/s`. Realistic target with Split-K is **`~30–45 tok/s`** (to be verified on A100), with **`0%` regression** on `ctx < 1024` via the dual graph bucket.
- **Binary size budget:** factor Stage 1 tightly to avoid 4 fully unrolled instantiations; estimate **`+12–30 KiB`** compressed PTX/cubin on `sm_80` (vs `58.0 KiB` remaining headroom under `1.800 MiB`). Measure stripped Linux `sm_75` and `sm_80` binary sizes before merging.

---

## 3. Workstream B — Fast Model Loading (CUDA & CPU)

### 3.1 Root Causes in Current Code
1. **CUDA cold load (`cuda_loader.rs:145-265`, `buffers.rs:216-274`):**
   - `quantize_bf16_to_q4_g64_into` already uses `rayon::par_chunks_mut` across rows, but its inner loop is scalar (BF16→F32, `max_abs`, `1.0 / eff_scale`, nibble packing).
   - `to_bf16_bytes` (`cuda_loader.rs:34-70`) is confirmed zero-copy (`Cow::Borrowed`) for `TensorDtype::BF16`.
   - Per-tensor work is strictly serialized: mmap read → quantize → synchronous `DeviceWeight::upload_q4_raw` → synchronous `Q4CacheWriter::write_entry` → `DontNeed`.
2. **CUDA warm load (`cuda_loader.rs:171-182`):**
   - Cached `.oktin` mmap slices are uploaded tensor-by-tensor via synchronous `cudaMemcpy` from **pageable** host memory.
   - Note: `oktin-cuda` **already exposes** `oktin_cuda_host_alloc`, `oktin_cuda_host_free`, `oktin_cuda_stream_create`, `oktin_cuda_stream_destroy`, `oktin_cuda_stream_sync`, `oktin_cuda_memcpy_h2d_async`, and `oktin_cuda_set_active_stream` in `crates/oktin-cuda/src/resident/ffi.rs:11-26, 152-153` (`mod.rs:245-247`).
3. **CPU load (`crates/oktin-core/src/cpu_engine/cpu_resident.rs:241-248`, `crates/oktin-quant/src/quant.rs:28-78`):**
   - `CpuLayer` loads sequentially (`for l in 0..n_layers`).
   - `Q4Matrix::from_bf16_bytes` (`crates/oktin-quant/src/quant.rs:28-78`) is **single-threaded** (`for row in 0..out_dim`, no `rayon`) and **scalar** (no AVX2/NEON), keeping exact **`f32` scales** (unlike CUDA `buffers.rs:251-253`, which rounds scales to BF16).

### 3.2 Phased Speedup Plan (Measured First)

#### Phase B0 (PR 0) — Per-Phase Load Timing Telemetry
- Emit a single concise summary line at load completion (in both CUDA and CPU loaders) breaking down elapsed ms across: `mmap_read`, `quantize`, `h2d_upload`, and `cache_write`.
- Purpose: verify actual bottlenecks on `2` vCPU T4 (`137 MB/s` cold, `245 MB/s` warm) vs `12` vCPU A100 before committing to B1/B2 engineering targets.

#### Phase B1 — SIMD `Q4_G64` Quantization (CUDA + CPU)
- **CUDA (`buffers.rs:216-274`):** runtime-dispatched AVX2 inner loop (with scalar fallback) for `64`-element `max_abs`, BF16 scale rounding, and nibble packing. Keep BF16 scale semantics unchanged.
- **CPU (`crates/oktin-quant/src/quant.rs:28-78`):** add `rayon::par_chunks_mut` + runtime-dispatched AVX2 inner loop to `Q4Matrix::from_bf16_bytes` while keeping exact `f32` scale semantics unchanged.
- **Rounding parity requirement:** `f32::round()` uses round-half-away-from-zero, whereas `_mm256_cvtps_epi32` uses MXCSR round-to-nearest-even. Implement explicit parity (or document/bound max quantized delta `<= 1` nibble step at exact `.5` ties) and add unit tests covering random + edge-case (`0`, subnormal, `±max`, `±0.5`) BF16 groups.

#### Phase B2 — Chunked Double-Buffered Pinned Upload + Background Cache Writer (CUDA)
- Reuse the existing `ffi.rs` pinned-memory and stream wrappers directly (no new CUDA runtime dependency); add only thin `cudaEvent_t` create/record/sync/destroy helpers.
- Allocate a temporary `2 × 16 MiB` pinned host staging slab, freed immediately when load finishes.
- **DMA overwrite safety:** attach one `cudaEvent_t` per staging slot. Call `cudaEventSynchronize(slot.done_event)` **before** the CPU writes into that slot for a new chunk.
- **Chunking for large tensors:** loop over tensors `> 16 MiB` (such as `embed_tokens` / `lm_head` at `~420 MiB` in `Q4_G64`) in `<= 16 MiB` chunks.
- **Immediate page release:** call `advise_dont_need` on the **source mmap slice** immediately after copying/quantizing into the pinned slot (DMA reads only the pinned buffer, keeping host RSS low on `12–16 GB` T4 VMs).
- **Separate sub-PR (3b) — Background `Q4CacheWriter`:** bounded channel (`depth = 2–4`), explicit thread join before reporting load complete, error propagation (non-fatal warning + deleting partial cache on IO error), and atomic `write → flush/sync → rename` finalization so truncated `.oktin` files are never reused.

#### Phase B3 — Bounded CPU Layer Prefetch (`MADV_WILLNEED`)
- Default behavior: keep layer quantization sequential (`rayon` already parallelizes inside each matrix after Phase B1) and issue `MADV_WILLNEED` prefetch for layer `l + 1`.
- Gate any concurrent multi-layer loading strictly behind `vcpu >= 8` and verified `check_load_headroom` budget, never blocking inside a `rayon` worker. Keep `LoadProgress` updates monotonic on the main collector thread.

---

## 4. Non-Goals & Rollout Order

- **Non-Goals:**
  - Do not change `.oktin` cache binary format (keep warm caches backward-compatible).
  - Do not relax security/ZDR invariants (`write_sidecar_private`, `zdr_strict`, bounded memory budgets).
  - Do not regress short-context decode (`95.66 tok/s` A100, `165.97 tok/s` T4 `1.7B`).
- **PR Sequence (each on its own branch + EGM review + benchmark gate):**
  1. **PR 0:** Per-phase load timing telemetry (`mmap_read`, `quantize`, `h2d_upload`, `cache_write`).
  2. **PR 1:** FlashDecoding Split-K for `k8v4` & `q8` (`hd128`, folded `-8.0f` bias, empty-split zeroing, `g_sum > 0` guard, dual CUDA Graph buckets).
  3. **PR 2:** Phase B1 (AVX2 `quantize_bf16_to_q4_g64_into` + `rayon`/AVX2 `Q4Matrix::from_bf16_bytes` with rounding-parity tests).
  4. **PR 3a:** Phase B2 chunked `2 × 16 MiB` pinned upload with per-slot `cudaEvent_t` + immediate source `advise_dont_need`.
  5. **PR 3b:** Background `Q4CacheWriter` with thread join, error handling, and atomic rename.
  6. **PR 4:** Phase B3 (`MADV_WILLNEED` prefetch for CPU layer `l + 1`).
  7. **Follow-up:** T4 `q8` `20,352`-tok output looping anomaly and `bf16` `hd128` flash prefill kernel.
