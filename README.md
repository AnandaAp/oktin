<p>
  <img src="assets/oktin-banner.svg?v=0.1.4.5" width="100%" alt="Oktin — Headless LLM Inference Engine in Rust with Native GPU Kernels" />
</p>

# Oktin

**Ultra-lightweight pure-Rust headless AI inference engine with native GPU kernels.**

Direct `SafeTensors`. Zero conversion. Zero Python. Zero Docker. Private by default.

<p>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.101%2B-CE422B?style=flat-square&logo=rust&logoColor=white" alt="Rust" height="20" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.1.4.5-0969DA?style=flat-square" alt="Release v0.1.4.5" height="20" /></a>
  <a href="https://github.com/oktin-labs/oktin/releases"><img src="https://img.shields.io/github/downloads/oktin-labs/oktin/total?style=flat-square&color=2DA44E&label=Downloads" alt="GitHub Downloads" height="20" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-BF8700?style=flat-square" alt="License" height="20" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/cargo--audit-0%20vulns-2DA44E?style=flat-square" alt="Security Audit" height="20" /></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/Dependencies-30%20crates-8250DF?style=flat-square" alt="Dependencies" height="20" /></a>
  <a href="https://github.com/sponsors/alifakbxr"><img src="https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-DB61A2?style=flat-square&logo=githubsponsors&logoColor=white" alt="Sponsor" height="20" /></a>
</p>

---

## Highlights

- **Tiny binaries (`30` crates):** **`1.31 MiB`** CPU-only (`1,376,448 B`) · **`1.80 MiB`** CUDA+NVRTC (`1,887,992 B`) · **`0.48 MiB`** `oktin-edge` (`505,888 B`).
- **Direct `SafeTensors`:** Memory-maps standard Hugging Face checkpoints straight from disk with no GGUF conversion (optional `.oktin` cache with `--verify-cache`). Excludes pre-quantized `AWQ`/`GPTQ`, `PEFT`/LoRA, and `auto_map` Python code.
- **Multimodal & modern architectures:** CUDA `embed`/`rerank`/`classify` (`BERT`, `RoBERTa`, `XLM-R`, `BGE-M3`), `Qwen3.5` Gated DeltaNet (`O(1)` linear attention), Sparse MoE (`Mixtral`, `Qwen2/3-MoE`), `Gemma 2/3`, `Phi-3/4`, pure-Rust `BitNet b1.58`, and feature-gated `vision` (RFC 1951 PNG) / `audio` (Whisper).
- **Gentle & private by default:** Fast-TurboQuant FWHT `i8` KV, `--memory-guard`, Elastic Governor (`cudaDeviceScheduleBlockingSync` lowers laptop CPU temps), and `--zdr-mode strict` (RAM-only, `0700`/`0600` local socket, no logs or `.kv` spill).
- **Embeddable everywhere:** CLI (`--json`, `--json-stream`), Rust SDK (`oktin-engine`), 8-symbol C-ABI (`oktin-ffi` + `oktin.h`), and OpenAI/Anthropic gateway (`oktin-edge`).

---

## Quick Start

```bash
# Linux / macOS — installs latest release (v0.1.4.5)
curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash

# Check hardware & run a model directly from Hugging Face
oktin doctor
oktin run Qwen/Qwen3-1.7B "Explain Rust ownership in two sentences."
```

**Windows (PowerShell) — installs latest release (`v0.1.4.5`):**
```powershell
irm https://raw.githubusercontent.com/oktin-labs/oktin/main/install.ps1 | iex
```

**From source:** `./install.sh --from-source` (optional `--cpu` or `--cuda`). **Offline mode:** `OKTIN_OFFLINE=1`.

---

## Common Commands

```bash
oktin doctor --reprobe --json                # hardware & backend report
oktin parity --all-backends                  # 18-op accuracy & live backend parity
oktin zdr --check --json                     # verify strict zero data retention
oktin inspect Qwen/Qwen3-1.7B --json         # header-only compat & RAM/VRAM estimate
oktin bench --model qwen3-1.7b --device gpu --runs 2 --json
echo "Hi" | oktin -q                         # quiet piped stdout for scripts/bots
echo "Hi" | oktin --json-stream              # NDJSON stream (<think> / <tool_call> parsed)
```

### Speculative decoding

Set `OKTIN_SPECULATIVE` for processes you start, or use `--speculative` to override it for one launch. The setting applies to `oktin serve` / `up`, daemons started by `run`, `bench` or piped input, and workers launched by `oktin-edge --worker-bin`. An already running daemon or external worker keeps its own settings.

```bash
oktin serve --model "$MODEL" --speculative ngram
oktin run "$MODEL" --speculative off
oktin serve --device gpu --model "$MODEL" --speculative draft --draft-model "$DRAFT"
```

The daemon supports `off`, greedy suffix `ngram`, and `draft` with a supplied draft model and CUDA execution. Explicit `off` suppresses both legacy n-gram settings and draft weight loading. Without either new setting, legacy `--speculative-ngram`, `OKTIN_SPECULATIVE_NGRAM=1` and `--draft-model` still apply. No draft is selected automatically.

Edge passes the chosen mode to its child as `OKTIN_SPECULATIVE`. The worker determines which modes it implements, including `mtp` and `dflash2`. The standard daemon rejects those two modes at startup.

### CPU worker counts

Set `OKTIN_THREADS` to choose the main CPU pool size. For a single resident CPU
stream, try `OKTIN_THREADS=4 OKTIN_DECODE_THREADS=2` on the process that runs
inference. This keeps four workers available for prompt batches and creates a
separate pool of two workers for single-token forwards that produce logits.
The pools are shared across requests, so concurrent requests can use both pools
at once. Benchmark on the target machine before enabling the second pool.

Experimental `OKTIN_DECODE_THREADS=auto` compares the main pool with half its
worker count (rounded down) on each resident engine using one timing history.

Experimental `OKTIN_DECODE_THREADS=workload` uses the same pools and keeps two
independent timing histories. A token uses the second history when estimated
K+V reads reach 1/32 of a layer’s dense Q4 projection bytes. This experimental
split uses model dimensions and current position. It ignores scales, sparse
routing and the output head. Both histories learn from actual latency and
persist across requests, so crossing the boundary can incur extra calibration.

Both modes warm up each width once per history. No tokens are replayed.
A single worker or pool creation failure keeps the main path. In `auto`
two opposite-order pairs decide if the same width wins both by at least
20%. Otherwise a third pair decides by median latency, with ties favoring
the main pool. Every 64 eligible calls, two fresh pairs must both clear
the same 20% margin to switch.

In `workload` each calibration uses three fresh pairs. Each score is
(main time − half time) / max(main time, half time), truncated to basis
points. Use the median score and its median absolute deviation (MAD).
Initially prefer half width if the score median exceeds MAD. On refresh
require at least 20% median savings and at most 10 percentage points MAD
to switch. A repeat win at that confidence doubles the gap between probes
from 64 to 128 and then 256 eligible calls. Otherwise reset it to 64.
These thresholds are heuristics. A single corrupted pair cannot overturn
two identical clean scores.

During extended gaps, time every 48th eligible call on the chosen pool.
Two consecutive checks at least 50% slower than that pool's latest
calibration median trigger a fresh comparison on the next eligible call.
Checks alone never change the thread count. Changes affecting only the
other pool may go unseen until the next scheduled comparison.

Experimental `OKTIN_DECODE_THREADS=multi` uses the same two workload
histories. It compares the main pool against half width, then challenges
the winner with three quarters and one quarter of the main width (rounded
down, minimum one, skipping duplicates and unavailable pools). For four
threads the order is 4, 2, 3, 1. Up to two extra Rayon pools are shared
across engines, increasing the number of resident threads. Only one pool
runs each forward. A missing half-width pool keeps the main path.

Each initial match takes two warmups and three paired measurements, using
the initial workload rule above. This costs up to 24 eligible forwards per
history. No tokens are replayed. After each 64 subsequent forwards one
challenger returns in rotation for three fresh pairs without warmup.
A switch requires 20% median savings and MAD at most 10 percentage points.
This mode uses a fixed refresh interval instead of workload's extended gaps.
Short requests may spend most of their time calibrating a new history.

Experimental `OKTIN_DECODE_THREADS=budget` gates the same multi-width
matches by the number of decode forwards still possible in this KV
history. The estimate uses the generation limit, remaining context space
and the next workload boundary. EOS, cancellation and speculative acceptance
can reduce actual opportunities. Calls without a generation horizon use
a one-forward budget.

The gate assumes a 10% gain on calls after a match. It charges each
challenger call at least half an incumbent call in extra cost, or the
estimated slowdown from reducing width (current / challenger − 1,
rounded up to tenths), whichever is greater. These are heuristics.
With four threads, the initial four-versus-two match needs at least 49
eligible calls including the eight calibration calls. A cold 16-token
request therefore stays on the main pool. Later short requests keep
the incumbent. A partially completed match can resume on a later request
with sufficient budget. An unaffordable refresh is deferred.

Experimental `OKTIN_DECODE_THREADS=empirical` starts with the same budget
rule. It keeps the most recent three-pair comparison per challenger in
each engine's KV history. Timings include pool dispatch and the forward.
They do not isolate scheduling or measure memory bandwidth directly.

For a known challenger, subtract MAD from its median signed savings.
Positive scores estimate gain. For a negative score of magnitude x,
estimate extra cost relative to the incumbent as x / (1 − x), capping
x at 0.909. Blend each estimate with the corresponding budget assumption
using three parts observation and one part prior. The same break-even
test then decides whether to spend calls on another comparison. These
weights are heuristics. Only a completed match can change the winner.

When the winner changes, discard unrelated estimates and retain the
reversed comparison against the previous incumbent. Estimates expire
after 256 calls in the settled state of that history. Unseen and expired
challengers use the budget rule. No measurements are written to disk.

Experimental `OKTIN_SHARED_PREFILL=1` shares packed activation scales and
biases across compatible resident Q4 QKV and gate/up projections on x86-64
with AVX-512 VNNI. It uses the direct four-row kernel for up to 128 output
rows when no shared panel exists. The setting is off by default because
some prompt lengths regressed in CPU tests. Benchmark with fixed thread
counts first to isolate the effect of sharing.

Experimental `OKTIN_PREFILL_THREADS=auto` tunes CPU resident prompt processing
independently. For example, set `OKTIN_THREADS=4 OKTIN_PREFILL_THREADS=auto
OKTIN_DECODE_THREADS=auto` to compare four workers with two for each stage.
The prefill tuner uses the same calibration schedule across requests, counting
only full non-final chunks. Final chunks keep their previous routing. Changing
the governor's chunk size resets prefill calibration. With one main worker,
unavailable workers or an unset prefill option, prefill uses its usual pool.
The half-width pool is shared with decode when the widths match. Otherwise
prefill can create an additional process-wide pool. Calibration adds latency
when a candidate is slower. Measure on representative prompts before enabling it.

Thread settings are read once per process as the pools initialize. Leave
`OKTIN_DECODE_THREADS` unset to use the main pool for all stages. Invalid values,
zero, counts at least as large as the main pool, and worker creation failures
also use the main pool. Work already running in an Oktin pool stays there.

### Local OpenAI / Anthropic Gateway (`oktin-edge`)

```bash
oktin serve --model qwen3-1.7b --device auto --quant q4
oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback
```

Routes: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `GET /v1/models/{id}`, `/tokenize`, `/detokenize`, `/v1/embeddings`, `/v1/rerank`, `/v1/classify`, `/v1/audio/transcriptions`, `/v1/mode`, `/v1/trim`, `/health`, `/metrics`. *(Non-loopback bind requires an API key; Oktin only parses wire envelopes and never executes tools or agent loops.)*

#### Model IDs and aliases

Use the exact daemon ID from `GET /v1/models` as the target. For a daemon listing `qwen3-1.7b`, the following command also exposes `org/chat` and `legacy`.

```bash
oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback \
  --model-alias org/chat=qwen3-1.7b --model-alias legacy=qwen3-1.7b
curl http://127.0.0.1:8080/v1/models/org/chat
curl http://127.0.0.1:8080/v1/models/org%2Fchat
```

Both URLs look up the same ID. Edge decodes the path once. Send the literal name `"model":"org/chat"` in JSON. Edge sends the target to the daemon and keeps the requested name in client responses. The daemon still controls which weights are loaded.

Aliases take precedence over matching daemon IDs. The list and detail routes expose an alias only while its target is listed. Its `root` identifies the target. Inference forwards the configured target directly, without a discovery round trip. Duplicate names, chains, cycles and aliases in dedicated worker mode are rejected at startup.

---

#### Dedicated JSON workers and screenshot grounding

Use `oktin-edge --bind 127.0.0.1:8081 --no-auth-loopback --socket /tmp/oktin-point/point.sock --worker-bin /path/to/owl-point` for a dedicated worker. Edge starts the program with `OKTIN_WORKER_SOCKET` set to the same private path. For a separately supervised worker use `--worker` with `--socket` instead. Give each worker a distinct socket in a private runtime directory.

The gateway handles HTTP, loopback and API-key policy, admission and metering. POST `/v1/point` accepts JSON containing a base64 PNG and target. A compatible point worker returns a proposal requiring review. One proposal may be in flight per gateway. The body limit is 16 MiB for point and chat, 2 MiB for text workers. GET `/health` checks the worker. Use `oktin-edge --bind 127.0.0.1:8081 --check` for a local probe.

Dedicated workers receive a standard IPC request with the original JSON in `prompt` and the gateway tenant in `system`. They reply through `oktin_ipc::worker` with bounded delta frames and a final status and usage event. This mode handles non-streaming requests on supported routes only. Regular daemon and streaming routes keep their default behavior when worker mode is off.

## Measured Benchmarks (`v0.1.4.5`, Q4)

For paired comparisons between commits, see the [CPU regression suite](scripts/cpu_regression/README.md).

| Model | Hardware / Backend | Load | TTFT | Decode | Peak RSS / VRAM |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `qwen3-1.7b` | `A100-SXM4-40GB` (`sm_80`, `k8v4`, #100) | — | `26.18 ms` | **`387.84 tok/s`** | `3,171 MiB` VRAM |
| `qwen3-14b` | `A100-SXM4-40GB` (`sm_80`, `k8v4`, #100) | — | `161.30 ms` | **`103.42 tok/s`** | `11,915 MiB` VRAM |
| `qwen2.5-3b-instruct` | `RTX 2080 Ti` (`sm_75`, Win11, #39) | — | `26.54 ms` | **`200.16 tok/s`** | — |
| `qwen3-1.7b` | `RTX 3050 Laptop` (`sm_86`, 4 GiB) | `380.75 ms` | `53.28 ms` | **`159.93 tok/s`** | `497 MiB` / `1,117 MiB` |
| `qwen3-4b` | `Tesla T4` (`sm_75`, 15 GiB, Colab 8vCPU) | `576 ms` | `39.3 ms` | **`90.71 tok/s`** | `425 MiB` / `2,701 MiB` |
| `qwen2.5-0.5b-instruct` | `RX 9070 XT` (`gfx1201`, WSL2 ROCm, #54) | `2,914 ms` | `71.10 ms` | **`117.22 tok/s`** | `2,141 MiB` / `313 MiB` |
| `qwen2.5-1.5b-instruct` | `Radxa Dragon Q8B` (ARM64 CPU, #95) | `5,681 ms` | `509.68 ms` | **`24.39 tok/s`** | `894 MiB` RSS |
| `qwen2.5-1.5b-instruct` | `Radxa Cubie A5E` (ARM64 `A55`, #97) | `112.2 s` | `4,646 ms` | **`4.04 tok/s`** | `840 MiB` RSS |

*Mini-LLM-BLAS INT8 `__dp4a`/MMA Q4_G64 prefill (zero `cuBLAS`), fused GPU Gumbel-Max sampling, and `cudaDeviceScheduleBlockingSync` default; opt into spin-wait with `OKTIN_CUDA_SPIN=1`.*

---

## Comparison (Pure LLM Inference Engines)

| | Oktin | `llama.cpp` | `vLLM` / `SGLang` | `TensorRT-LLM` |
| :--- | :--- | :--- | :--- | :--- |
| **Binary / size** | **1.31–1.80 MiB** | Multi-MiB C++ (+ libs) | GB-scale stack | GB-scale stack |
| **Dependencies** | **30** crates; no Python/Docker/`cuBLAS` | C/C++ (+ CUDA opt.) | Python + CUDA | TensorRT + CUDA + NCCL |
| **Model format** | Direct HF `SafeTensors` | `GGUF` conversion | Direct HF `SafeTensors` | TRT engine compile |
| **Privacy default** | `ZdrMode::Strict`, `0600` socket | Flags vary | Configurable | Host-managed |
| **Embed surfaces** | Rust SDK + C-ABI + `oktin-edge` | C API + HTTP | Python / HTTP | C++ / Python |

---

## Backends & Architecture

4-tier DAG enforced by [`workspace_dag.rs`](crates/oktin-engine/tests/workspace_dag.rs): **Tier 0** Foundations (`protocol`, `hw`, `kv`, `loader`, `quant`, `scheduler`, `ipc`) → **Tier 1** Contract (`backend`, `tokenizer`) → **Tier 2** Backends (`core`, `cuda`, `rocm`, `metal`, `vulkan`) → **Tier 3** Surfaces (`engine`, `ffi`, `daemon`, `oktin-edge`).

| Backend | Crate | Status |
| :--- | :--- | :--- |
| **CPU (SIMD)** | `oktin-core` | **Hardware-validated** (`x86_64` AVX2/AVX-512 + `ARM64` NEON/dotprod #95/#97) |
| **NVIDIA CUDA** | `oktin-cuda` | **Hardware-validated** (`A100 sm_80`, `L4 sm_89`, `T4 sm_75`, `RTX 2080 Ti sm_75`, `RTX 3050 sm_86`, `MX130 sm_50`; #39/#100) |
| **AMD ROCm / HIP** | `oktin-rocm` | **Hardware-validated** (`RX 9070 XT gfx1201`, WSL2 ROCm 7.2.3: `117.22 tok/s`, 8/8 live HIP parity, #54) |
| **Vulkan 1.3** | `oktin-vulkan` | **Shader/compute-validated** (`Intel Arc A750`, 18/18 SPIR-V + `VK_LAYER_KHRONOS_validation` 0 errors, `DEVICE_LOCAL` staging, live parity) |
| **Apple Metal** | `oktin-metal` | CI-compiled (`macos-latest`), Parity Oracle tested; awaiting Apple Silicon receipt |

Help verify your hardware: `./scripts/verify_hardware.sh` → [Benchmark Receipt](.github/ISSUE_TEMPLATE/benchmark_receipt.yml).

---

## Docs & Verification

[`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`MEMORY_MODEL.md`](docs/MEMORY_MODEL.md) · [`ZDR_POLICY.md`](docs/ZDR_POLICY.md) · [`REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) · [`EMBEDDER_GUIDE.md`](docs/EMBEDDER_GUIDE.md) · [`ROADMAP.md`](ROADMAP.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md)

```bash
cargo fmt --all -- --check && cargo clippy --locked --workspace --all-targets -- -D warnings && cargo test --locked --workspace
```

---

## Sponsors

Oktin is built and maintained independently as a 100% open-source Apache-2.0 project with no paywalled features. Sponsorships go directly toward cloud GPU testing (T4, L4, A100, ROCm), real hardware test devices (ARM64 SBCs, low-VRAM GPUs, Intel Arc), and cross-platform validation.

<a href="https://github.com/sponsors/alifakbxr">
  <img src="https://img.shields.io/badge/Sponsor%20on%20GitHub-alifakbxr-black?style=for-the-badge&logo=githubsponsors" alt="Sponsor alifakbxr on GitHub" />
</a>

[Become a sponsor on GitHub Sponsors](https://github.com/sponsors/alifakbxr) (monthly tiers from $5/mo and one-time tiers available).

---

Licensed under **[Apache License 2.0](LICENSE)** ([`NOTICE`](NOTICE)).
