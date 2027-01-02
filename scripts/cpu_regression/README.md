# CPU regression suite

Run on an idle Linux host with Python 3, GNU tar, Git and the repo's Rust
toolchain. Use only trusted commits and local model files. Cargo executes
build scripts from both revisions. The runner archives committed sources
into temporary directories and appends the same test worker to each copy.
It uses the current checkout's harness and fixtures, ignoring uncommitted
engine changes. No model download or production binary change is required.

From the repository root, update the baseline and run one comparison per model.

```sh
git fetch upstream dev
python3 scripts/cpu_regression/run.py --output kernels.json
python3 scripts/cpu_regression/run.py --baseline upstream/dev --candidate HEAD \
  --model /models/Qwen2.5-0.5B-Instruct/model.safetensors --output qwen25.json
python3 scripts/cpu_regression/run.py --model /models/Qwen3-1.7B/model.safetensors.index.json \
  --output qwen3.json
```

Use a new output path for every run. Provide a local commit SHA instead
of upstream/dev if the upstream remote has another name. Both commits must
support the worker's internal CPU APIs. Keep RAM available for two resident
models. Use taskset to restrict eligible CPUs. The runner selects the first
four allowed logical CPUs by default, clears inherited OKTIN_* overrides
for workers, and sets OKTIN_THREADS to the selected count. Set --threads
to match the available quota. Affinity does not reserve exclusive cores.

## Cases

The CLI shows actual token counts. JSON includes a `workloads` object keyed
by case, with `fixture`, `prompt_tokens`, `cached_tokens`, and `generated_tokens`
for generation or `batch_vectors` for kernels. Each raw row also carries
these fields. Use `run.workload(case)` in
custom wrappers. The numeric values in `CASES` are worker protocol codes.
For example, `6524.ids` contains 963 tokens. Warm reuses 221 of 222 tokens.


Without a model only mv and mm run. With a model all cases run by default.
For a shorter comparison append `--cases mv mm short medium`.

| Case | Input | Output | Measurement |
|---|---:|---:|---|
| mv | 1 vector | 896 floats | ms per matmul over 512 calls |
| mm | 64 vectors | 64 × 896 floats | ms per matmul over 8 calls |
| short | 9 tokens | 64 tokens | TTFT and decode |
| medium | 222 | 16 | TTFT and decode |
| long | 444 | 16 | TTFT and decode |
| very_long | 963 | 16 | TTFT and decode |
| warm | 222 | 16 | repeat medium with 221 cached tokens |

The synthetic 896 × 896 Q4 projection uses prepared activations. It
excludes weight packing and input preparation. Generation uses Qwen token
ID fixtures from the replacement prompts used in the CPU audit, named by
character count. These reproduce the length categories of PR #133. Use
compatible Qwen vocabularies. Context is 2048, temperature zero, repetition
penalty one, with no EOS stop. Each cold call resets KV. The warm case
primes KV outside the timer. TTFT includes prefill and first-token
selection, excluding loading and tokenization. Decode measures elapsed
milliseconds from first to last token divided by the intervening steps.
Throughput in tokens/s equals 1000 divided by decode ms.

## Decision rule

Each worker warms each case once. Every measured pair runs sequentially.
The runner shuffles equal numbers of AB and BA orders with seed 133 and
reverses case order on alternating pairs. A denotes baseline and B candidate.
All kernel output bits and generated token IDs must equal the first baseline
warmup for that case, including subsequent warmups. This checks deterministic
output parity and does not measure perplexity or full-logit equality.

JSON contains revisions, environment metadata, output hashes, per-pair
latencies, marginal medians and the median of paired B/A latency ratios.
Positive changes mean slower. For n independent pairs and m reported metrics,
use the largest k with 2 × Pr[Binomial(n, 0.5) < k] ≤ 0.05/m. The interval
uses ordered ratios k and n+1−k (one-based). This gives at least 95% joint
coverage under independent pairs via Bonferroni within a run. VM load
correlation can weaken that guarantee.

- **regression** means the entire interval exceeds 1 + --budget (default 5%).
- **within_budget** means the upper bound is at most that limit.
- **inconclusive** means the interval spans the limit. Plan more pairs on
  quieter hardware before drawing conclusions. With 12 pairs and 12 metrics
  the interval spans the observed minimum and maximum. Prefer --pairs 30
  for a release decision. The count must be even and at least 12.

A completed comparison exits 1 for any regression and 0 otherwise, including
inconclusive results. A worker, build or parity failure exits nonzero without
a completed report. Review the verdicts before claiming an improvement.
CI runs unit tests and a kernel smoke test. Timing comparisons belong on a
controlled host. To run the analysis tests locally use
`python3 -m unittest discover -s scripts/cpu_regression`.

## Compare decode thread settings

Use the same revision on both sides to isolate thread selection. The
runner builds that revision once and starts two independent worker
processes from the same executable. Both workers share the CPU affinity
mask and main pool size. They execute sequentially.

```sh
python3 scripts/cpu_regression/run.py --baseline HEAD --candidate HEAD \
  --threads 4 --baseline-decode main --candidate-decode auto \
  --model /models/Qwen3-1.7B/model.safetensors.index.json \
  --cases short medium --output auto.json
```

Both decode flags default to main (no override). Choose auto to probe
the half-width pool with one history, workload for separate histories by
relative KV traffic, or a positive integer smaller than --threads to
request a fixed pool. The runner checks for the environment variable in
the selected engine source. Verify that the revision implements the chosen
mode. The JSON worker_overrides field records requests, not the actual
width of each token. Automatic tuning state persists across calls and
includes periodic probes. Use identical case lists and seeds across runs.
The kernel microbenchmarks bypass the generation loop.

Each ratio_by_order entry is a median B/A latency ratio restricted to
pairs with A first (AB) or B first (BA). Inspect these for sensitivity
to order. Only the combined interval determines the verdict.
