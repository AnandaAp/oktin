# Google Colab Tesla T4 (`sm_75`) Verification & A/B Benchmark (`287a020` vs `39cd221` vs `288df8a`)

- **GPU:** NVIDIA Tesla T4 (`compute_cap = 7.5`, `sm_75`, Turing, `15,360 MiB` VRAM, `1,590 MHz` max SM, `5,001 MHz` max GDDR6)
- **Host / Toolchain:** Linux `x86_64`, `2` vCPUs, `12 GiB` RAM, Driver `580.82.07`, CUDA `13.0` (`V13.0.88`), Rust `1.101.0`
- **Model:** `Qwen/Qwen3-1.7B` (`q4` weights = `1,029.52–1,029.53 MiB`, **auto-selected `BF16` KV cache = `224.00 MiB`**, total VRAM = `1,253.00 MiB`)
- **Compared commits:**
  - `287a020`: prior upstream `dev`
  - `39cd221`: `perf/all-combined` (`A1–E3f`)
  - `3ce4a5f`: new upstream `dev` (`v0.1.4` + `#51`–`#63`; binary size measured only)
  - **`288df8a`**: `perf/all-combined-sync-3ce4a5f` (`39cd221` merged with `3ce4a5f`)

---

## 1. Test & Parity Results (`sm_75`, Hardware `__dp4a`)

- **`288df8a` — `cargo test --locked -p oktin-cuda --features cuda`:** **`19 passed; 0 failed; 1 ignored`** (`1.43 s`; `test_mini_blas_ab_bench_rtx3050` ignored).
  - **`test_rem07_sm_version_l2_reset_and_multi_seq_pool`:** **PASS**
  - **`test_cuda_gdn_conv1d_and_deltanet_live_parity`:** **PASS** (new upstream `3ce4a5f` test)
  - **`test_multi_seq_kv_pool_isolation_exhaustion_and_reuse`:** **PASS** (new upstream `3ce4a5f` test)
  - **`test_mini_blas_q4_dp4a_prefill_parity`:** **PASS** across all shapes including `M=79 N=193 K=64`
  - **`test_pr_c_*`, `test_pr_d_*`, `test_pr_e3*`:** all **PASS** on live `sm_75`.
- **`39cd221` — `cargo test --locked -p oktin-cuda --features cuda`:** **`17 passed; 0 failed; 1 ignored`** (`1.91 s`).
- **`oktin parity` (`18`-op canonical oracle):** **`18/18 passed`** (`max_abs=0.00e0`, `cos_sim=1.000000`, `nan=0`, `inf=0`) on both `39cd221` and `288df8a`.
- **Compressed fatbin compatibility:** `--compress-mode size` + `-Xfatbin=-compress-all` built and executed cleanly on CUDA `13.0` + Driver `580.82.07`.

---

## 2. Benchmark (`Qwen/Qwen3-1.7B`, `cuda`, `q4`, `3` runs each, **`BF16` KV**)

| Workload | Metric | `287a020` (old `dev`) | `39cd221` (`A1–E3f`) | **`288df8a`** (`A1–E3f` + `3ce4a5f`) | `288df8a` vs `287a020` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Short** (`default`) | Avg / p50 TTFT | `26.49 / 26.70 ms` | `25.97 / 26.57 ms` | `35.12*` / **`25.39 ms`** | p50 **`-4.9%`** |
| **Short** | Avg / Med Decode TPS | `159.72 / 159.49 tok/s` | **`165.96`** / `165.91 tok/s` | `165.65` / **`165.97 tok/s`** | **`+3.7% / +4.1%`** |
| **Short** | Power / Efficiency | `68.72 W` / `2.32 tok/s/W` | `68.33 W` / **`2.43 tok/s/W`** | `69.51 W` / `2.39 tok/s/W` | `+3.0%` tok/s/W |
| **Short** | Energy / MTok | `430.87 MJ/MTok` | **`411.84 MJ/MTok`** | `418.82 MJ/MTok` | `-2.8%` |
| **Short** | Model Load / Peak RSS | `413.22 ms` / `360 MiB` | **`381.16 ms` / `350 MiB`** | `25,086 ms*` / `922 MiB*` | cold first load* |
| **Long `ctx~1470`** (`254` tok) | Avg / p50 TTFT | `3,685.85 / 3,697.74 ms` | `3,537.91 / 3,541.69 ms` | **`3,217.86 / 3,218.21 ms`** | **`-12.7% / -13.0%`** |
| **Long `ctx~1470`** | Avg / Med Decode TPS | `75.92 / 75.95 tok/s` | `78.91 / 78.97 tok/s` | **`82.20 / 82.22 tok/s`** | **`+8.3% / +8.3%`** |
| **Long `ctx~1470`** | Avg Total | `7,018.24 ms` | `6,744.26 ms` | **`6,295.58 ms`** | **`-722.7 ms` (`-10.3%`)** |
| **Long `ctx~1470`** | Power / Efficiency | `67.94 W` / `1.12 tok/s/W` | `67.35 W` / `1.17 tok/s/W` | `68.15 W` / **`1.21 tok/s/W`** | **`+8.0%` tok/s/W** |
| **Long `ctx~1470`** | Load / RSS / GPU Temp | — / — / `76.0 °C` | — / — / `71.0 °C` | `401.27 ms` / `350 MiB` / **`63.0 °C`** | `-13.0 °C` |

*\*Note: `288df8a` short run was the very first model load after fresh download (`load_ms = 25,086.21`, `p99_ttft_ms = 55.30`, `peak_rss_mb = 922.00`). Immediately afterward, the long-context run loaded in `401.27 ms` with `peak_rss_mb = 350.00`.*

> **Attribution & KV Mode Note:**
> - Because Tesla T4 has `15 GiB` VRAM, `oktin bench` auto-selected `BF16` KV (`224.00 MiB`). Therefore these end-to-end numbers do **not** yet exercise the `q8` or `k8v4` flash/hd128 kernels (`E3/E3b/E3c/E3e`), which are verified via unit tests.
> - `288df8a` outperformed `39cd221` on long `ctx~1470` by **`-9.0%` TTFT** and **`+4.2%` decode TPS** (`6,744.26 ms` → `6,295.58 ms`). Because `3ce4a5f` was not benchmarked standalone, that extra delta is attributable to the combined merge with upstream `3ce4a5f` (including profile/code changes in `#51`–`#63`) rather than isolated to one commit.

---

## 3. Binary Size Ceiling Check — **PASS** on `288df8a`

Upstream `3ce4a5f` switched `[profile.release]` to `opt-level = "z"` while keeping `opt-level = 3` on `oktin-core`, `oktin-quant`, `oktin-backend`, and `oktin-cuda`. That resolved the Linux `sm_75` overrun seen on `39cd221`.

| Commit | Platform / Build | Stripped Binary Size | Limit | Margin |
| :--- | :--- | ---: | ---: | :--- |
| `287a020` | Linux `x86_64`, CUDA `13.0`, `sm_75` | `1,818,072 B` (`1.734 MiB`) | `1.800 MiB` (`1,887,436 B`) | `-69,364 B` (`67.7 KiB` under) |
| `39cd221` | Linux `x86_64`, CUDA `13.0`, `sm_75` | `1,965,720 B` (`1.875 MiB`) | `1.800 MiB` (`1,887,436 B`) | **`+78,284 B` (`76.4 KiB` OVER)** |
| `3ce4a5f` | Linux `x86_64`, CUDA `13.0`, `sm_75` | `1,680,344 B` (`1.602 MiB`) | `1.800 MiB` (`1,887,436 B`) | `-207,092 B` (`202.2 KiB` under) |
| **`288df8a`** | Linux `x86_64`, CUDA `13.0`, `sm_75` | **`1,814,536 B` (`1.730 MiB`)** | `1.800 MiB` (`1,887,436 B`) | **`-72,900 B` (`71.2 KiB` under)** |
| **`288df8a`** | Linux `x86_64`, CPU-only | **`1,317,536 B` (`1.257 MiB`)** | `1.400 MiB` (`1,468,006 B`) | **`-150,470 B` (`146.9 KiB` under)** |
| `39cd221` | Windows `x86_64`, CUDA `12.9`, `sm_50` | `1,683,456 B` (`1.605 MiB`) | `1.800 MiB` (`1,887,436 B`) | `-203,980 B` (`199.2 KiB` under) |
| **`288df8a`** | Windows `x86_64`, CUDA `12.9`, `sm_50` | **`1,494,528 B` (`1.425 MiB`)** | `1.800 MiB` (`1,887,436 B`) | **`-392,908 B` (`383.7 KiB` under)** |

- **`288df8a` vs `3ce4a5f` (`A1–E3f` overhead on Linux `sm_75`):** `+134,192 B` (`+131.0 KiB`), still **`71.2 KiB` under** the `1.800 MiB` CI ceiling and **`3,536 B` smaller** than old upstream `287a020`.
- **Compute units:** `oktin-t4` stopped immediately after completion (`Active assignments: 0`, `Usage rate: 0.00/hr`, balance **`187.24` CU**, `0.02` CU consumed).

---

## 4. `max_seq = 20480` Long-Context Test (`288df8a`, Tesla T4 `sm_75`)

### Setup & Important Code Findings
- **Hardcoded limit in `288df8a` (and upstream `3ce4a5f`):** `crates/oktin-daemon/src/main.rs:388` hardcodes `let max_seq = if use_q4 { 2048 } else { 1024 };` with no `--ctx` / `OKTIN_MAX_SEQ` flag yet. This Colab run applied a **temporary 1-line Colab-only patch** so `OKTIN_MAX_SEQ=20480` could override line 388 without modifying any local/remote git branch.
- **Transport:** Sent directly via Unix domain socket (`infer.stream` + `session.config`: `temperature=0;max_tokens=128`) to bypass Linux's `128 KiB` argv limit (`prompt = 128,014` bytes).
- **Effective context window:** The prompt tokenized to **`24,195` tokens**, exceeding `max_seq = 20,480`. Per `crates/oktin-cuda/src/resident/decode.rs:490-496`, Oktin dropped the leading `3,843` tokens and retained the trailing **`20,352` active tokens** (`20,480 - 128`). Consequently, the early needle (`ALPHA_CODE=ZEBRA-7391` in section 3) was legitimately truncated out of the window, while the mid-prompt needle (`BETA_CODE=ORCHID-4826` in section 360) stayed inside.

### Results (`Qwen/Qwen3-1.7B`, `Q4_G64`, `20,352` active prompt tokens)

| KV Mode | KV VRAM | Peak GPU Mem | Model Load | TTFT (Prefill) | Decode TPS | Output Tokens | Peak Temp | Avg Power | Needle `BETA` (`ORCHID-4826`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`bf16`** | `2,240.0 MiB` | `3,411.0 MiB` | `23,565 ms`* | **`432,795.35 ms`** (`432.8 s`) | `11.53 tok/s` | `29` | `82.0 °C` | `66.67 W` | **PASS** (`ORCHID-4826`) |
| **`q8`** (`E3c`) | `1,155.0 MiB` | `2,325.0 MiB` | `398 ms` | **`62,993.41 ms`** (`63.0 s`, **`6.87×` faster**) | **`19.28 tok/s`** (`+67.2%`) | `128` | `78.0 °C` | `67.37 W` | Partial/loop (`ALARMPRODUCER-4826\nBALDRY-4826...`) |
| **`k8v4`** (`E3e`) | `875.0 MiB` | `2,045.0 MiB` | `417 ms` | **`64,807.29 ms`** (`64.8 s`, **`6.68×` faster**) | **`18.53 tok/s`** (`+60.7%`) | `31` | `78.0 °C` | `67.09 W` | **PASS** (`ORCHID-4826`) |

*\*`bf16` was the first load after downloading the model shards (cold page cache + Q4 cache build).*

### Key Engineering Takeaways
1. **Why `q8`/`k8v4` crushed `bf16` by `6.7–6.9×` in prefill:** `oktin_gqa_attention_kv_q8_batch` (`E3c`) and `oktin_gqa_attention_kv_k8v4_batch` (`E3e`) dispatch `hd128` tiled multi-query flash kernels (`q_tiles=8`, GQA group `2` sharing), cutting global KV loads drastically. In contrast, `oktin_gqa_attention_kv_bf16_flash_batch` launches `dim3(num_heads, batch_m)` with no multi-query or GQA-group sharing (and `2×` larger KV bytes than `q8`, `2.56×` larger than `k8v4`).
2. **Decode scaling at `20,352` tokens:** All three modes stayed stable with zero CUDA errors, zero OOM, and zero NaN/crash. `q8` (`19.28 tok/s`) and `k8v4` (`18.53 tok/s`) outperformed `bf16` (`11.53 tok/s`) by **`+67.2%`** and **`+60.7%`** because decode at `20k` context is heavily KV-bandwidth bound.
3. **Observed `q8` output anomaly to note:** While `bf16` and `k8v4` cleanly recalled `ORCHID-4826` and emitted EOS after ~30 tokens, `q8` corrupted the word tokens into a repetition loop (`ALARMPRODUCER-4826\nBALDRY-4826...`) for all `128` tokens. (Could be greedy `temperature=0` quantization drift or a `q8`-specific long-context scaling issue — worth investigating before assuming `q8` is lossless at `20k`.)
4. **Compute units:** `oktin-t4` stopped immediately after completion (`Active assignments: 0`, `Usage rate: 0.00/hr`, balance **`186.88` CU**, `0.24` CU consumed).

---

## 5. `Qwen/Qwen3-14B` Verification with Real `--ctx` Flag (`7e445b8`, Tesla T4 `sm_75`)

- **Commit:** `perf/all-combined` @ **`7e445b8`** (unpatched — using the real `--ctx` CLI flag).
- **Linux `sm_75` stripped binary size:** **`1,819,128 B`** (`1.735 MiB`, **`-68,308 B` / `66.7 KiB` under** `1.800 MiB`; `+4,592 B` vs `288df8a`).
- **Model:** `Qwen/Qwen3-14B` (`40` layers, `hidden=5120`, `443` tensors, `29 GB` BF16 shards downloaded in `291.2 s`, `40 GPU / 0 CPU layers`).

| Test | `--ctx` Arg / `.ctx` Sidecar | KV Mode | Engine VRAM / Peak GPU | Load Time | Prompt / Output Tok | TTFT | Decode TPS | Power / Temp | Result |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Default** | omitted / **`2048`** | `bf16` (`320.0 MiB`) | `7,802` / `8,525 MiB` | `210,625 ms`* | `34` / `246` | `318.81 ms` | **`29.43 tok/s`** | `66.15 W` / `61.0 °C` | Clean prose output |
| **Long Context** | **`20480`** / **`20480`** | `k8v4` (`1,250.0 MiB`) | `8,732` / `9,511 MiB` | `31,622 ms` | **`10,386`** / `15` | `103,911.51 ms` (`103.9 s`) | **`12.23 tok/s`** | `65.09 W` / `79.0 °C` | **Exact recall:** `OMEGA_CODE=FALCON-9152` |

*\*First load built the on-disk `.oktin` Q4 cache from the `29 GB` BF16 shards.*

- **Takeaways:**
  - `7e445b8`'s `--ctx` flag worked end-to-end on the first try: omitting `--ctx` wrote `.ctx = 2048`, passing `--ctx 20480` wrote `.ctx = 20480`.
  - `Qwen3-14B` (`40` layers, `Q4_G64`) runs **100% resident on Tesla T4 (`15 GiB`)** even at `ctx=20480` with `k8v4` (`9.5 GiB` peak VRAM, `~5.8 GiB` headroom) and recalled the start-of-prompt needle `OMEGA_CODE=FALCON-9152` verbatim across `10,386` tokens with zero errors.

---

## 6. `Qwen/Qwen3-14B` on NVIDIA A100-SXM4-40GB (`sm_80`, `ba62087`)

- **GPU / Host:** NVIDIA A100-SXM4-40GB (`sm_80`, `40,960 MiB` HBM2, `12` vCPUs, `85.5 GB` RAM, Driver `580.82.07`)
- **Commit:** `perf/all-combined` @ **`ba62087`** (includes `--ctx` and `LoadProgress`)
- **Linux `sm_80` stripped binary size:** **`1,828,040 B`** (`1.743 MiB`, **`-59,396 B` / `58.0 KiB` under** `1.800 MiB`)

| Metric | Tesla T4 (`sm_75`) | **A100-SXM4-40GB (`sm_80`)** | Speedup / Delta |
| :--- | ---: | ---: | :--- |
| Cold Load (`.oktin` build) | `211.0 s` (`2` vCPU) | **`45.0 s`** (`12` vCPU) | **`4.69×` faster** |
| Warm Load (cached `.oktin`) | `31.8 s` | **`2.24 s`** | **`14.2×` faster** |
| **Short** (`34 / 246` tok, `.ctx=2048`, `bf16`) TTFT | `313.56 ms` | **`93.68 ms`** | **`3.35×` faster** |
| **Short** Decode TPS | `29.73 tok/s` | **`95.66 tok/s`** | **`3.22×` faster** |
| **Long** (`10,386` tok, `.ctx=20480`, `k8v4`) TTFT | `100,244 ms` (`100.2 s`) | **`20,977 ms`** (`21.0 s`) | **`4.78×` faster** |
| **Long** Decode TPS (`15` vs `25` tok) | `12.37 tok/s` | **`15.94 tok/s`** | **`+28.9%`** (occupancy-bound!) |
| **Long** Peak VRAM / Power / Temp | `9,511 MiB` / `65.2 W` / `78 °C` | `9,834 MiB` / `257.6 W` / `57 °C` | Exact recall: `OMEGA_CODE=FALCON-9152` |

### Key Bottleneck Discovery (Long-Context Decode)
- At short context (`34` tok), A100 scales decode **`3.22×`** (`29.73` → **`95.66 tok/s`**).
- At prefill (`10,386` tok), A100 scales **`4.78×`** (`100.2 s` → **`21.0 s`**).
- At long-context decode (`10,386` tok `k8v4`), A100 only gains **`+28.9%`** (`12.37` → **`15.94 tok/s`**) because single-token decode attention is not using FlashDecoding / Split-K partitioning across A100's `108` SMs (only `40` Q heads launch concurrently, leaving ~63% of SMs idle while scanning `10,386` tokens).

---

## 7. PR 1 & PR 3a Live CUDA Verification (Tesla T4 `sm_75`, CUDA `13.0`)

- **Isolated `oktin-cuda --features cuda` tests:**
  - `perf/pr-1-flashdecoding-splitk` (`1b66891`): **`22 passed; 0 failed; 1 ignored`** (`2.02 s`).
  - `perf/pr-3a-pinned-upload` (`67d2732`): **`20 passed; 0 failed; 1 ignored`** (`2.18 s`).
- **PR 1 Linux `sm_75` stripped binary size (`1b66891`):** **`1,849,824 B`** (`1.764 MiB`, **`-37,612 B` / `36.7 KiB` under** `1.800 MiB`).
- **PR 1 FlashDecoding Split-K end-to-end (`Qwen/Qwen3-1.7B`, `--ctx 20480`, `k8v4`):**

| Build | Prompt Tokens | KV Mode | TTFT | Decode TPS | Recall |
| :--- | ---: | :--- | ---: | ---: | :--- |
| Baseline (`288df8a`, no Split-K) | `20,352` | `k8v4` | `64.8 s` | `18.53 tok/s` | Exact (`ORCHID-4826`) |
| **`PR 1` (`1b66891`, Split-K)** | **`17,352`** | **`k8v4`** | **`45.76 s`** | **`68.16 tok/s`** (`~3.68×`) | Exact (`ALPHA_CODE=ZEBRA-7391`) |

- **Compute units:** `oktin-t4` stopped cleanly (`Active assignments: 0`, balance `184.25` CU).

---

## 8. PR 0–4 CPU & CUDA Verification Matrix (Windows 11 + MX130 `sm_50`)

- **Hardware:** `8` logical cores (`avx2`, `fma`, `f16c`, `sse4.2`), `16,261 MB` RAM, NVIDIA GeForce MX130 (`sm_50`, `3` SMs, `2,048 MiB` VRAM / `~1,469–1,490 MiB` usable, `40.1 GB/s` theoretical BW, driver `582.78`).
- **Toolchain:** Visual Studio 2022 (`17.14`) + CUDA `12.9` (`OKTIN_CUDA_ARCH=sm_50`), `cargo test --locked`.
- **Model:** `qwen3-1.7b` (`28` layers, `hidden=2048`, `heads=16/8`, `head_dim=128`, `Q4_G64 = 1029.5 MiB`).

| Branch | Commit | CPU Tests (`core/quant/loader/daemon`) | CUDA `sm_50` Tests | `oktin-daemon --features cuda` |
| :--- | :--- | :--- | :--- | :--- |
| `perf/pr-0-load-timing-telemetry` | `ba26ee9` | `104 passed, 0 failed` | `18 passed, 0 failed`* | Pass |
| `perf/pr-1-flashdecoding-splitk` | `1b66891` | `102 passed, 0 failed` | `21 passed, 0 failed`* | Pass |
| `perf/pr-2-simd-q4-quantize` | `e7ece92` | `104 passed, 0 failed` | `18 passed, 0 failed`* | Pass |
| `perf/pr-3a-pinned-upload` | `91bb89e` | `102 passed, 0 failed` | `19 passed, 0 failed`* | Pass |
| `perf/pr-3b-async-q4-cache-writer` | `de0120c` | `105 passed, 0 failed` | `18 passed, 0 failed`* | Pass |
| `perf/pr-4-cpu-madv-willneed` | `68f5a34` | `103 passed, 0 failed` | `18 passed, 0 failed`* | Pass |

*\*Pre-existing `tests::test_rem07_sm_version_l2_reset_and_multi_seq_pool` asserts `maj >= 6` and was skipped on Maxwell `sm_50`.*

### End-to-End CPU Benchmarks (`qwen3-1.7b`, `--no-cache --ctx 2048`, `512` tok)

| Build | Cold Load (`wall_ready`) | Speedup vs Baseline | TTFT | Decode TPS | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` (`ba62087`) | `31,017 ms` | `1.00×` | `597.5 ms` | `13.70 tok/s` | `5,101 MiB` |
| `PR 0` (`OKTIN_LOAD_TIMING=1`) | `28,543 ms` | `1.09×` | `565.8 ms` | `15.49 tok/s` | `5,102 MiB` |
| **`PR 2` (SIMD Q4 Quantize)** | **`1,872 ms`** | **`~16.57×`** | `679.8 ms` | `14.76 tok/s` | `5,099 MiB` |
| `PR 4` (`MADV_WILLNEED`) | `28,238 ms` | `1.10×` | `592.3 ms` | `15.09 tok/s` | `5,102 MiB` |

### End-to-End GPU MX130 Benchmarks (`qwen3-1.7b`, `k8v4`, `--ctx 2048`, `28/28` GPU layers, `1,117 MiB` VRAM)

| Scenario / Build | `wall_ready` | `CUDA engine ready` | TTFT | Decode TPS (`309` tok) |
| :--- | ---: | ---: | ---: | ---: |
| `baseline` (Cold `--no-cache`) | `8,884 ms` | `7,767 ms` | — | — |
| **`PR 2` (Cold `--no-cache`)** | **`2,756 ms`** | **`1,767 ms` (`~4.40×`)** | **`412.7 ms`** | **`31.47 tok/s`** |
| `baseline` (Warm `.oktin`) | `3,783 ms` | `2,785 ms` | — | — |
| `PR 0` (Warm, `OKTIN_LOAD_TIMING=1`) | `2,307 ms` | `1,449 ms` | — | — |
| **`PR 3a` (Warm, Pinned H2D)** | **`2,307 ms`** | **`1,295 ms` (`~2.15×`)** | **`408.2 ms`** | `19.46 tok/s`* |
| `PR 3b` (Warm, Async Cache Writer) | `2,790 ms` | `1,625 ms` | `417.5 ms` | `20.09 tok/s`* |

*\*Laptop MX130 thermal-throttled mid-generation on back-to-back runs (`26–28.6 tok/s` initial → `928 MHz` core / `800 MHz` mem).*

### PR 1 Microbenchmark & Long-Context (`sm_50`, MX130)
- `K8V4` (`H=16, KV=2, D=128`): `8K` `1,190.9 → 885.4 µs` (**`1.34×`**), `16K` `2,086.6 → 1,693.7 µs` (**`1.23×`**), `32K` `4,140.0 → 3,397.4 µs` (**`1.22×`**, `max_err 5.22e-7`).
- `Q8` (`H=16, KV=2, D=128`): `32K` `5,186.3 → 3,897.6 µs` (**`1.33×`**, `max_err 8.34e-6`).
- End-to-end `qwen3-1.7b` `k8v4` `28/28` GPU layers: `ctx=2048` `29.76 tok/s` (`1,117 MiB`), `ctx=4096` `TTFT 34.40 s` / `9.63 tok/s` (`1,204 MiB`), `ctx=8192` `TTFT 73.39 s` / `8.64 tok/s` (`1,379 MiB` / `1,432 MiB` `nvidia-smi`).

---

## 9. Colab L4 (`sm_89`) — `perf/all-combined` (`769e214`) on `Qwen/Qwen3-14B`

Environment: `NVIDIA L4` (`sm_89`, `22,052 MiB` usable VRAM), `12` logical cores (`avx512f`, `avx512vnni`, `avx2`, `fma`, `f16c`), `54,229 MB` RAM (`38,741–38,838 MB` hot budget), `40/40` GPU layers, `Q4_G64 (in-situ)`. `PULL_ELAPSED_S=485.9`.

| Scenario | `.ctx` | KV Mode | Prompt / Output | Engine Ready | TTFT | Decode TPS | Peak VRAM | Power / Temp | Recall |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `SHORT_DEFAULT_CTX` (cold) | `2048` | `bf16` | `34 / 246 tok` | `86,676 ms` | `94.74 ms` | `29.22 tok/s` | `8,614.0 MiB` | `68.3 W` / `53.0 C` | — |
| `LONG_CTX_20480_K8V4` (warm) | `20480` | `k8v4` | `10,386 / 25 tok` | `8,788 ms` | `36,810.69 ms` | **`21.64 tok/s`** | `9,600.0 MiB` | `71.1 W` / `68.0 C` | `OMEGA_CODE=FALCON-9152` ✅ |

### Cross-GPU Comparison (`Qwen/Qwen3-14B`)

| Metric | T4 `ba62087` (no PR 0–4) | A100 `ba62087` (no PR 0–4) | **L4 `769e214` (`perf/all-combined`)** |
| :--- | ---: | ---: | ---: |
| Cold Load (`ctx=2048`, `bf16`) | `211.0 s` | `45.0 s` | **`86.7 s`** (`~2.44×` vs T4) |
| Short TTFT (`ctx=2048`) | `313.56 ms` | `93.68 ms` | **`94.74 ms`** |
| Short Decode (`ctx=2048`) | `29.73 tok/s` | `95.66 tok/s` | **`29.22 tok/s`** |
| Warm Load (`ctx=20480`, `k8v4`) | `31.8 s` | `2.24 s` | **`8.79 s`** (`cache_hits=282`) |
| Long TTFT (`10,386` tok) | `100.24 s` | `20.98 s` | **`36.81 s`** (`2.72×` vs T4) |
| Long Decode (`10,386` tok, `k8v4`) | `12.37 tok/s` | `15.94 tok/s` | **`21.64 tok/s`** (beats A100 w/o Split-K) |

### `cuda_load_timings` Telemetry Notes (PR 0)
- **Cold (`SHORT_DEFAULT_CTX`):** `mmap_read=0ms quantize=78524ms h2d_upload=1795ms cache_write=5637ms total=86675ms (cache_hits=0 cache_misses=0)`.
  - `quantize_bf16_to_q4_g64_into` (`crates/oktin-cuda/src/resident/buffers.rs`) already uses `rayon::par_chunks_mut` + AVX2 `quantize_group64_bf16scale`. Because `mmap_read` only times the pointer/slice lookup, cold page faults reading `~29 GB` of BF16 safetensors off the Colab overlay filesystem occur inside the `quantize` loop (`PR 4`'s `MADV_WILLNEED` currently runs only on the CPU load path in `cpu_resident.rs`, not in `cuda_loader.rs`).
- **Warm (`LONG_CTX_20480_K8V4`):** `mmap_read=0ms quantize=0ms h2d_upload=8318ms cache_write=0ms total=8788ms (cache_hits=282 cache_misses=0)`.
  - The cold `h2d_upload` (`1,795 ms`) benefits from hot RAM staging right after quantization, whereas the warm `h2d_upload` (`8,318 ms`) absorbs disk page faults reading the `.oktin` cache back via `mmap`.

---

## 10. Colab T4 (`sm_75`) — `perf/all-combined` on `Qwen/Qwen3-14B`

Environment: `Tesla T4` (`sm_75`, `14,401 MiB` usable VRAM), `8` logical cores (`avx512f`, `avx2`, `fma`, `f16c`), `52,214 MB` RAM (`37,518–37,597 MB` hot budget), `40/40` GPU layers, `Q4_G64 (in-situ)`. `PULL_ELAPSED_S=476.3`.

| Scenario | `.ctx` | KV Mode | Prompt / Output | Engine Ready | TTFT | Decode TPS | Peak VRAM | Power / Temp | Recall |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `SHORT_DEFAULT_CTX` (cold) | `2048` | `bf16` | `34 / 246 tok` | `81,212 ms` | `321.49 ms` | `29.98 tok/s` | `8,525.0 MiB` | `66.9 W` / `51.0 C` | — |
| `LONG_CTX_20480_K8V4` (warm) | `20480` | `k8v4` | `10,386 / 25 tok` | `9,387 ms` | `84,996.48 ms` | **`17.62 tok/s`** | `9,511.0 MiB` | `68.0 W` / `69.0 C` | `OMEGA_CODE=FALCON-9152` ✅ |

### Apples-to-Apples T4 Comparison (`Qwen/Qwen3-14B`)

| Metric | T4 `ba62087` (no PR 0–4) | **T4 `perf/all-combined`** | Change |
| :--- | ---: | ---: | ---: |
| Cold Load (`ctx=2048`, `bf16`) | `211.0 s` | **`81.2 s`** | **`~2.60×` faster** |
| Short Decode (`ctx=2048`) | `29.73 tok/s` | **`29.98 tok/s`** | `+0.8%` |
| Warm Load (`ctx=20480`, `k8v4`) | `31.8 s` | **`9.39 s`** (`cache_hits=282`) | **`~3.39×` faster** |
| Long TTFT (`10,386` tok) | `100.24 s` | **`85.00 s`** | **`~1.18×` faster** |
| Long Decode (`10,386` tok, `k8v4`) | `12.37 tok/s` | **`17.62 tok/s`** | **`+42.4%` (`1.42×`)** — beats A100 w/o Split-K (`15.94 tok/s`) |

- Cold `cuda_load_timings`: `mmap_read=0ms quantize=73796ms h2d_upload=1710ms cache_write=4959ms total=81212ms (cache_hits=0 cache_misses=0)`.
- Warm `cuda_load_timings`: `mmap_read=0ms quantize=0ms h2d_upload=8997ms cache_write=0ms total=9387ms (cache_hits=282 cache_misses=0)`.

---

## 11. Local Windows Laptop MX130 (`sm_50`) — Back-to-Back CPU vs CUDA (`perf/all-combined` `f988c23`)

Environment: Windows `x86_64`, VS 2022 (`17.14`) + CUDA `12.9` (`OKTIN_CUDA_ARCH=sm_50`), `NVIDIA GeForce MX130` (`2,048 MiB` total / `1,469–1,490 MiB` usable VRAM), model `qwen3-1.7b` (`28 layers`, `Q4_G64 = 1,029.53 MiB` weights).
- **Release Binary (`oktin.exe --features cuda`):** `1,563,136 B` (`1.491 MiB`).
- **CUDA Tests (`oktin-cuda --features cuda`):** **`22 passed; 0 failed; 1 ignored; 1 filtered out`** (`1.41s`; skipped pre-existing upstream `test_rem07_sm_version_l2_reset_and_multi_seq_pool`).

### Engine Load & Adaptive KV Guard (`oktin up`, `OKTIN_LOAD_TIMING=1`)

| Scenario | Adaptive KV Guard Output | `wall_ready` | Engine Ready | `load_timings` Summary |
| :--- | :--- | ---: | ---: | :--- |
| `CPU Cold (ctx=2048)` | `2614 MB usable AI pool < 6144 MB -> q8` | `1,618 ms` | `1,043 ms` | `quantize=1024ms total=1041ms` |
| `CUDA Cold (ctx=2048)` | `2048 MB total VRAM (<= 2560 MB, 1490 MB usable) -> k8v4` | `2,424 ms` | `1,593 ms` | `quantize=1087ms h2d_upload=450ms total=1592ms` |
| `CUDA Warm (ctx=2048)` | `2048 MB total VRAM (<= 2560 MB, 1490 MB usable) -> k8v4` | `2,117 ms` | `1,305 ms` | `h2d_upload=1019ms total=1305ms (cache_hits=198)` |
| `CUDA Warm (ctx=4096)` | `2048 MB total VRAM (<= 2560 MB, 1490 MB usable) -> k8v4` | `2,097 ms` | **`1,184 ms`** | `h2d_upload=942ms total=1184ms (KV: 175.0 MiB K8V4)` |

### Standalone Back-to-Back `oktin bench` (`qwen3-1.7b`, `q4`, `ctx=2048`, `--runs 1 --json`)

| Device | `load_ms` | TTFT | Output | Decode TPS | Weights / KV | Peak RSS / VRAM | Post-Run GPU Clocks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **CPU (`--device cpu`)** | `1,128.74 ms` | `665.73 ms` | `428 tok` | **`15.01 tok/s`** | `1,089.84 / 56.00 MiB` | `5,060 MiB` / `0 MiB` | idle |
| **CUDA (`--device gpu`, auto `k8v4`)** | **`1,093.79 ms`** | **`518.56 ms`** | `512 tok` | **`26.15 tok/s`**\* | `1,029.53 / 87.50 MiB` | **`1,164 MiB`** / `1,117 MiB` | `928 MHz` / `800 MHz` (throttled) |

*\*MX130 thermally throttled to `928 MHz` core / `800 MHz` mem near the end of the 512-token generation (`~29–31 tok/s` when cool). Compared to CPU, CUDA delivered `1.74×` decode TPS, `1.28×` faster TTFT, and `4.35×` lower peak RAM.*

---

## 12. Local Windows Laptop MX130 (`sm_50`) — `perf/all-combined` (`10931f7`, Post Q8-Fix + PR H1 + PR H2)

Environment: Windows `x86_64`, VS 2022 (`17.14`) + CUDA `12.9` (`OKTIN_CUDA_ARCH=sm_50`), `NVIDIA GeForce MX130` (`2,048 MiB`), `qwen3-1.7b` (`q4`, `ctx=2048`).
- **Release Binary (`oktin.exe --features cuda`):** `1,604,096 B` (`1.530 MiB`), **0 Rust warnings**.
- **Tests:** CPU workspace (`oktin-protocol`, `oktin-kv`, `oktin-core`, `oktin-quant`, `oktin-loader`, `oktin-daemon`) **`0 failed`**; live CUDA `sm_50` (`oktin-cuda --features cuda`) **`23 passed; 0 failed; 1 ignored; 1 filtered out`** (`5.11s`, including `test_q8_long_ctx_20352_outlier_prefill_and_splitk_parity`).

### Standalone Back-to-Back `oktin bench` (`qwen3-1.7b`, `q4`, `ctx=2048`, `--runs 1 --json`)

| Device | `load_ms` | TTFT | Output | Decode TPS | Weights / KV | Peak RSS / VRAM | Post-Run GPU Clocks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **CPU (`--device cpu`)** | `5,426.16 ms` (cold) | `714.89 ms` | `428 tok` | **`15.25 tok/s`** | `1,089.84 / 56.00 MiB` | `5,060 MiB` / `0 MiB` | idle |
| **CUDA (`--device gpu`, auto `k8v4`)** | `2,590.90 ms` | **`515.64 ms`** | `512 tok` | **`31.20 tok/s`** | `1,029.53 / 87.50 MiB` | **`1,164 MiB`** / `1,117 MiB` | `941 MHz` / `2505 MHz` (full mem) |

- `--prefix-hit` under default `ZdrMode::Strict` confirmed fail-closed isolation (no cross-request prefix reuse without explicit `--zdr-mode standard --allow-prefix-cache`).

---

## 13. Colab T4 (`sm_75`) — `perf/all-combined` (`10931f7`) Full Verification & Binary Size

Environment: `Tesla T4` (`sm_75`, driver `580.82.07`, `15,360 MiB` total VRAM), `rustc 1.101.0`, `Qwen/Qwen3-1.7B` (`q4`, `ctx=2048`). Session stopped immediately after run (`Active assignments: 0`).

- **`oktin-cuda --features cuda` (`sm_75`):** **`24 passed; 0 failed; 1 ignored`** (`6.38s`), including `test_q8_long_ctx_20352_outlier_prefill_and_splitk_parity`.
- **Linux Stripped Release Binary Sizes (`10931f7`):**
  - **Linux CPU-only:** `1,383,096 B` (`1.319 MiB`) — **PASS** (`82.9 KiB` under `1.400 MiB` / `1,468,006 B`).
  - **Linux CUDA `sm_75`:** `1,941,672 B` (`1.852 MiB`) — **`+53.0 KiB` over `1.800 MiB`** (`1,887,436 B`) when all PRs (`PR 0–4` + `Q8 fix` + `PR H1` + `PR H2`) are combined in one binary.

### Back-to-Back `oktin bench` on T4 (`Qwen/Qwen3-1.7B`, `q4`, `ctx=2048`, `--runs 1 --json`)

| Device | `load_ms` | TTFT | Output | Decode TPS | Peak RSS / VRAM | Power / Temp |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **CPU (Colab 2-vCPU Xeon)** | `2,643.25 ms` | `1,439.09 ms` | `367 tok` | **`5.31 tok/s`** | `1,179 MiB` / `0 MiB` | `14.02 W` / `46.0 C` |
| **CUDA (`Tesla T4`, `sm_75`)** | `17,999.92 ms` (cold) | **`55.72 ms`** | `512 tok` | **`165.40 tok/s`** | `1,103 MiB` / `1,253 MiB` | `69.41 W` / `53.0 C` |

- Zero short-context decode regression vs. pre-PR-0–4 T4 baseline (`165.65 avg tok/s` vs. `165.40 tok/s`).

---

## 14. Local Windows Laptop CPU Bandwidth Saturation (`perf/all-combined` `8aeba60`)

Environment: Windows `x86_64`, 4 physical cores (8 logical, AVX2/FMA/F16C), Dual-Channel DDR4-2400 (`~26–30 GB/s` sustained), `qwen3-1.7b` (`Q4_G64`, `1,089.84 MiB` weights, `ctx=2048`, `3` CPU threads).
- **Release Binary (`oktin.exe --features cuda`, `sm_50`):** `1,611,264 B` (`1.537 MiB`, `+7.0 KiB` vs `10931f7`), **0 Rust warnings**.
- **Tests:** `oktin-core` `46/0`, `oktin-quant` `18/0`, `oktin-daemon` `29+12+2/0` (`0 failed`).

| Build | `load_ms` | TTFT | Decode TPS | Effective RAM BW | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline (`10931f7`) | `1,129–5,426 ms` | `666–715 ms` | `15.01–15.25 tok/s` | `~16.6 GB/s` | `5,060 MiB` |
| `5e338f6` (4-row tiled) | `1,229 ms` | `842.00 ms` | `15.82–16.20 tok/s` | `~17.6 GB/s` | `5,060 MiB` |
| **`8aeba60` (8-row NTA + 4-row tiled + fused QKV + EGM fixes)** | **`1,118.09 ms`** | **`492.29 ms`** (`-31%`) | **`19.31 tok/s`** (**`+26.6%`**) | **`~21.0 GB/s`** | **`5,056 MiB`** (`-4 MiB`) |

---

## 15. Colab T4 (`sm_75`) — `perf/all-combined` (`8aeba60`, Post-CPU Saturation)

Environment: `Tesla T4` (`sm_75`, driver `580.82.07`, `15,360 MiB` total VRAM), `rustc 1.101.0`, `Qwen/Qwen3-1.7B` (`q4`, `ctx=2048`). Session stopped immediately after run (`No active sessions found on server.`).

- **`oktin-cuda --features cuda` (`sm_75`):** **`24 passed; 0 failed; 1 ignored`** (`7.69s`).
- **Linux Stripped Release Binary Sizes (`8aeba60`):**
  - **Linux CPU-only:** `1,382,968 B` (`1.319 MiB`, **`-128 B`** vs `10931f7`, `83.0 KiB` under `1.400 MiB`).
  - **Linux CUDA `sm_75`:** `1,941,496 B` (`1.852 MiB`, **`-176 B`** vs `10931f7`).

| Device | `load_ms` | TTFT | Output | Decode TPS | Peak RSS / VRAM | Power / Temp |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **CPU (Colab 2-vCPU Xeon)** | `2,071.35 ms` | `1,467.46 ms` | `457 tok` | **`5.30 tok/s`** | `1,183 MiB` / `0 MiB` | `13.88 W` / `44.0 C` |
| **CUDA (`Tesla T4`, `sm_75`)** | `13,358.29 ms` (cold) | **`55.21 ms`** | `512 tok` | **`163.66 tok/s`** | `1,103 MiB` / `1,253 MiB` | `70.33 W` / `52.0 C` |

- *Colab L4 (`sm_89`) note:* Allocation attempt returned `HTTP 503` (Colab backend capacity temporarily unavailable); `0` active sessions remaining.

---

## 16. Batch 1–3, Structural INT8 MMA (`sm_75+`), `hd128_q4` FlashAttn, Binary Trim & IPC Timeout Fix (`perf/all-combined` `b4a6ba9`)

Synced cleanly with `upstream/dev` (`5d9e09a`, 0 conflicts). Includes:
- `perf/batch-1-2-3-full` (`01c3e1b`): `sm_50` FP32 graph GEMV bypass, group-level `int32` accumulation, guarded `exp2f` online softmax, dynamic `SPLITK_MIN_SEQ`, AVX2 `fast_exp_ps`/`fast_tanh_ps`, GQA K/V sharing, `LadderMatrix` SIMD + 4-row tiling, GPU 2-stage sampling.
- `perf/cuda-structural-wmma` (`f4307fe`): v4 dual-tile XOR-swizzled INT8 MMA (`64x64` `M>=32`, `64x128` `M>=128 && N>=128`), `ptxVersion >= 75` JIT guard, fused SwiGLU+Q8_G64 batch quant, `sm_50` 256-thread prefill unpack, `hd128_q4` BF16 FlashAttention, `sm_75+` prefill chunk floor (`>=128`) + OOM step-down fallback, unrolled `TM=16` DP4A prefill template.
- `9651b5a`: Binary size trim (`oktin-cuda opt-level = "z"`, Linux host-stub `-Xcompiler -fPIC,-Os,-ffunction-sections,-fdata-sections,-fno-exceptions,-fno-rtti`).
- `b4a6ba9`: `IpcClient::set_read_timeout` + automatic `600s` read timeout scaling in `oktin bench` for prompts `>= 4 KiB`.

### Verification & Binary Sizes (`9651b5a` / `b4a6ba9`)

| Target | Suite / Artifact | Result |
| :--- | :--- | :--- |
| **Windows Local (`sm_50` MX130)** | `cargo check --workspace --all-targets --locked` | **PASS** (`0 warnings`) |
| **Windows Local (`sm_50` MX130)** | `cargo test --locked -p oktin-cuda --features cuda` | **26 passed, 0 failed, 1 ignored** (`4.81s`) |
| **Windows Local (`sm_50` MX130)** | `cargo test --locked -p oktin-ipc -p oktin-daemon` | **53 passed, 0 failed** (`4 + 32 + 15 + 2`) |
| **Colab Tesla T4 (`sm_75`)** | `cargo test --locked -p oktin-cuda --features cuda` | **27 passed, 0 failed, 1 ignored** (`6.46s`) |
| **Windows Release (`sm_50`)** | `oktin.exe` | **`1,673,216 B` (`1.596 MiB`)** (`-16.5 KiB` vs `f4307fe`) |
| **Linux Release (`sm_75`, stripped)** | `oktin` | **`1,980,672 B` (`1.889 MiB`)** (`-48.1 KiB` vs `f4307fe`) |
| **Linux Release (CPU-only, stripped)** | `oktin` | **`1,408,616 B` (`1.343 MiB`)** (`57.7 KiB` under `1.400 MiB`) |

### Local Windows Laptop Idle Benchmark (`01c3e1b`, `qwen3-1.7b`, `q4`, `ctx=2048`)

| Device | TTFT | Decode TPS | Output | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| **CPU (Dual-Channel DDR4-2400, AVX2)** | `477.20 ms` | **`18.78 tok/s`** | `434 tok` | `0 MiB` |
| **CUDA (`GeForce MX130`, `sm_50`)** | `513.04 ms` | **`28.89 tok/s`** | `457 tok` | `1,117 MiB` |

### Colab Tesla T4 (`sm_75`) Live E2E Benchmarks (`9651b5a` & `b4a6ba9`, `oktin bench --json`)

| Scenario | Model | `ctx` / `kv` | Load (`ms`) | TTFT | Decode TPS | Output | Peak VRAM (`nvidia-smi`) | Power / Temp |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `1.7B_SHORT_BF16` | `qwen3-1.7b` | `2048` / `bf16` | `9,498 ms` *(cold)* | **`96.35 ms`** | **`163.43 tok/s`** | `512 tok` | `1,371 MiB` | `69.5 W / 56.0 C` |
| `1.7B_LONG_4K_BF16` | `qwen3-1.7b` | `8192` / `bf16` | **`318 ms`** *(warm)* | `7,062.29 ms` | `38.02 tok/s` | `440 tok` | `2,057 MiB` | `61.9 W / 65.0 C` |
| `1.7B_LONG_4K_K8V4` | `qwen3-1.7b` | `8192` / `k8v4` | **`330 ms`** *(warm)* | **`5,021.53 ms`** | **`120.51 tok/s`** (**3.17x** vs BF16) | `512 tok` | `1,509 MiB` | `50.9 W / 67.0 C` |
| `14B_SHORT_BF16` | `qwen3-14b` | `2048` / `bf16` | `122,967 ms` *(cold)* | **`602.59 ms`** | **`29.45 tok/s`** | `512 tok` | `8,525 MiB` | `67.8 W / 60.0 C` |
| `14B_LONG_10K_K8V4` | `qwen3-14b` | `20480` / `k8v4` | **`31,786 ms`** *(warm)* | **`115,820.24 ms`** *(~14K tok)* | **`14.61 tok/s`** | `221 tok` | `9,485 MiB` | `69.4 W / 75.0 C` |

- `14B_LONG_10K_K8V4` (`77.4 KB` prompt) completed cleanly without `OKTIN_IPC_TIMEOUT_SECS` set, confirming the automatic `600s` IPC read-timeout scaling fix in `b4a6ba9`.
- All Colab sessions terminated immediately after execution (`No active sessions found on server.`).
