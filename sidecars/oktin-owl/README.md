# Native Qwen3-VL image inference in Oktin

This runner uses the Oktin resident Q4 decoder, BF16 KV, native CUDA vision kernels and interleaved rotary positions. The Rust image and tokenizer libraries handle input and output. It handles one image per request, one request at a time. The default model ID is gui-owl-1.5-8b. Set OKTIN_MODEL_ID for other checkpoints.

## Checkpoint contract

The visual tower reads the feed-forward width, depth, DeepStack indices and projection dimensions from config.json and checks tensor shapes and BF16 dtypes before upload. The CUDA path uses a 16-head vision tower, 16×16 patches, two temporal slices, spatial merge factor two and 48×48 learned position embeddings. Both single and sharded SafeTensors are supported.

| Qwen3-VL configuration | Head width | Vision depth | DeepStack indices | Projection |
| --- | ---: | ---: | --- | ---: |
| 2B | 64 | 24 | 5, 11, 17 | 2048 |
| 4B | 64 | 24 | 5, 11, 17 | 2560 |
| 8B / GUI-Owl 1.5 8B | 72 | 27 | 8, 16, 24 | 4096 |
| 32B | 72 | 27 | 8, 16, 24 | 5120 |

The decoder requires a dense Qwen3-VL checkpoint with head dimension 128, interleaved M-RoPE sections [24,20,20], Qwen image and end tokens, and enough VRAM for all layers. Vision shapes also cover 30B-A3B and 235B-A22B. Their MoE decoders are outside this runner. Only GUI-Owl 1.5 8B has been exercised end to end.

## Build and run

The supplied container targets SM86. From the repository root, build and run with a local copy of a compatible checkpoint.

```sh
docker build -f sidecars/oktin-owl/Containerfile -t oktin-owl .
docker run --rm --gpus all -p 127.0.0.1:8004:8080 \
  -v "$MODEL_DIR:/models:ro" oktin-owl
```

The API exposes GET /health, GET /v1/models and non-streaming POST /v1/chat/completions. The decoder uses greedy sampling. It accepts text or one PNG or JPEG data URI. For the point contract it checks each proposed token against the JSON prefix grammar and consults the logits when a token would break the schema or terminate an incomplete response. It returns a validated point or null. The yes/no contract has output validation. Arbitrary grammars and video are unsupported. Bind only on a trusted network. There is no authentication in this runner.

## Tuning

- OKTIN_VL_FLASH_FROM selects the first layer using fused attention. The default 0 applies it to every block. Set the value to the tower depth for the dense reference path or to 17 for a partial comparison. The fused path processes all heads in one launch and avoids the quadratic score buffer. Accumulation uses FP32, inputs and outputs use BF16.
- An optional persistent Q4 weight cache needs a writable directory mounted at /cache for UID 10001, XDG_CACHE_HOME=/cache and OKTIN_OWL_REVISION set to the exact 40-character checkpoint commit. Use a new revision for changed weights. The first launch prepares the cache. Set RAYON_NUM_THREADS to bound CPU quantization parallelism.
- The most recent frame, its visual features and reusable prefix remain in memory. A different image invalidates the prefix. Text-only inference also invalidates the visual KV prefix. Request timings include vision_ms, prefill_ms, predicted_ms and cache_n.

## Tests

From this directory, run the CPU contract tests and the small CUDA numerical tests on a compatible GPU.

```sh
cargo test --locked --lib
nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math tests/attention.cu -o /tmp/oktin-attn
/tmp/oktin-attn
nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math tests/tower.cu -o /tmp/oktin-tower
/tmp/oktin-tower
```

The attention test compares sampled rows to an independent CPU calculation and checks all outputs for finiteness. The tower test compares fused and reference paths on a small irregular grid with synthetic weights. Neither measures checkpoint accuracy.
