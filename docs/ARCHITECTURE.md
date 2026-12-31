# How Oktin Works (Architecture)

Oktin is built like a neat 4-story building. Each floor handles one simple job and only talks to the floors below it. That keeps the app tiny (**1.92 MiB** CUDA+NVRTC / **1.37 MiB** CPU-only), fast, and easy to fix without breaking anything else.

This 4-tier rule is checked automatically by a test ([`crates/oktin-engine/tests/workspace_dag.rs`](../crates/oktin-engine/tests/workspace_dag.rs)).

## The 4 Tiers

| Tier | Crates | What It Does | Technical Role |
| :--- | :--- | :--- | :--- |
| **Tier 0 — Foundations** | `oktin-protocol`, `oktin-hw`, `oktin-kv`, `oktin-loader`, `oktin-quant`, `oktin-scheduler`, `oktin-ipc` | Shared types, private safe logging, hardware & temperature checks, memory saving, model reading, private local socket | DTOs (`KvMode`, `ZdrMode`, `ZdrPolicy`, `TrimLevel`, `ErrorCode`, `EngineError`, `RunReceipt`), `oktin_log!`, `runs.jsonl` helpers, Elastic Governor (`auto`/`shared`/`dedicated`, `--memory-guard`, CPU/mem PSI + thermal step-down, `prefill_chunk >= 32` floor), `power.rs`, KV cache (`q8`, `k8v4`, `turbo`, `Affine8`/`Affine4`), zero-copy `SafeTensors`/`.oktin` loading, quant math, `BatchScheduler` + `hybrid_dp`, private per-UID IPC (`0700` dir / `0600` socket) |
| **Tier 1 — Shared Rulebook** | `oktin-backend`, `oktin-tokenizer` | Makes sure every CPU and GPU gets the exact same math answers, and converts text into numbers (tokens) | 18-op `ComputeBackend` trait (+ `batched_gemm_f32` fallback), `HybridCpuOverflow`, `SamplingConfig`/`sample_logits`, `CanonicalOp`, Parity Oracle, pure BPE tokenizer |
| **Tier 2 — Math Engines** | `oktin-core` (CPU), `oktin-cuda`, `oktin-rocm`, `oktin-metal`, `oktin-vulkan` | Runs the AI model on whatever processor your computer has | SIMD CPU engine (`CoreError`, `GenerateStreamParams`, `CpuLinearAttn` GDN, `kv_turbo` FWHT, `MoeExpertCache`, `bitnet_158`, `vision` RFC 1951 PNG, `audio` Whisper layers), modular CUDA (`mini_blas_gemm.cu` INT8 `oktin_dp4a` / `sm_80+` `m16n8k32` SMEM prefill + BF16 tiled prefill, `sm_80+` BF16 HMMA FlashAttention-2 & GQA Split-K, bit-exact `sm_60+` `GpuQ4Quantizer`, GDN kernels, `embed`/`rerank`/`classify`, `cudaDeviceScheduleBlockingSync` default, `libnvrtc.so` JIT), ROCm/HIP (18 ops + Windows HIP SDK / RDNA 1–4 + 6-kernel live HIP parity), Metal MSL (18 ops), FP64-free Vulkan 1.3 (18 SPIR-V shaders) |
| **Tier 3 — User & App Surfaces** | `oktin-engine`, `oktin-ffi`, `oktin-daemon`, `sidecars/oktin-edge` | The command-line app, libraries for developers, and local API server | Rust SDK (`generate`, `generate_text`; `Auto`/`Cpu` in `v0.1.4`, explicit `backend_unavailable` for unwired GPU `DevicePolicy`), C-ABI (8 symbols in `oktin.h` + RAII `ActiveCancelGuard`), CLI/daemon (`CudaRuntimeState`, `cold_load.rs` `OKTIN_QUANT_DEVICE` admission, `progress.rs` zero-dep `ProgressWriter`, `rocm_loader.rs` `Q4_G64` ROCm dispatch, `detect_active_gpu_banner()`, `ModelProfileRegistry`, `doctor --json`, `zdr`, `bench --prefix-hit`, `parity`, `schema`), decoupled OpenAI/Anthropic gateway (`oktin-edge` with `/v1/completions`, `/v1/responses`, `/tokenize`, `/detokenize`, `/v1/embeddings`, `/v1/rerank`, `/v1/classify`, `/v1/audio/transcriptions`, non-loopback API key guard, `ZeroizeBuf`, connection cap `503`, smuggling/CSRF guards) |

## Quick Map: Where Do I Edit?

| If you want to… | Go to… |
| :--- | :--- |
| Add or change a CLI command or `--help` | `crates/oktin-daemon/src/cli/` |
| Change an HTTP/SSE route or security guard | `sidecars/oktin-edge/src/` |
| Edit shared settings, `oktin_log!`, or `runs.jsonl` | `crates/oktin-protocol/src/lib.rs` |
| Fix `SafeTensors` or `.oktin` model loading | `crates/oktin-loader/src/` |
| Tune CPU/GPU kernels or 18-op math parity | `crates/oktin-{cuda,rocm,metal,vulkan}/` or `crates/oktin-core/` |
| Adjust KV cache eviction or memory cleanup | `crates/oktin-kv/src/` |
| Tune VRAM budget, Elastic Governor, or laptop cooling | `crates/oktin-hw/src/` |
| Update private local socket rules (`0700`/`0600`) | `crates/oktin-ipc/src/lib.rs` |
| Change the C library wrapper | `crates/oktin-ffi/src/` + `crates/oktin-ffi/include/oktin.h` |

## Host memory during resident loading

The native .oktin, SafeTensors and Q4 cache readers share a file-backed weight map. Its policy depends on the lifetime of the bytes. On 64-bit Linux, a resident loader can release clean file pages once it has copied or quantized a complete tensor. Oktin drops the local mapping pages first, then uses the original file descriptor for POSIX_FADV_DONTNEED. The advice excludes partial boundary pages and never requests a zero-length file range. A cold load can still require memory for the largest tensor, filesystem read-ahead and staging.

- Call `advise_tensor(name, AdviceHint::DontNeed)` after the last source read, including all views of a fused tensor. Returning a borrowed slice alone does not establish that the copy is complete.
- Call `advise_streaming` for repeated mmap reads and partial sampling. Built-in readers keep the backing cache in this path. Wrappers that delegate to another loader should forward both advice methods.
- Set `OKTIN_RELEASE_WEIGHTS=0` before opening the model to retain shared file pages and restore normal prefetch for frequent reloads. By default, resident loads on supported Linux targets skip explicit next-layer prefetch and keep one file descriptor per weight mapping. Other targets use mapping advice only.

File-cache release is advisory. Other readers can keep pages resident. For comparisons use the same checkpoint and measure the service cgroup's memory peak, swap-out count, file residency, readiness time and output parity. No system-wide cache flush is required.
