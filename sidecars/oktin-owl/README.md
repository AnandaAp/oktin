# Oktin Owl

Single-image GUI-Owl 1.5 8B inference on an NVIDIA SM86 GPU. The separate runner uses Oktin's resident CUDA Q4 decoder, BF16 KV, a 27-block BF16 vision transformer, DeepStack and interleaved rotary positions. The vision code uses CUDA WMMA with FP32 accumulation. The Rust image and tokenizer libraries handle input and output.

From the repository root, build and run with a local copy of the complete Hugging Face mPLUG/GUI-Owl-1.5-8B-Instruct checkpoint.

```sh
docker build -f sidecars/oktin-owl/Containerfile -t oktin-owl .
docker run --rm --gpus all -p 127.0.0.1:8004:8080 \
  -v "$MODEL_DIR:/models:ro" oktin-owl
```

For persistent Q4 **weight** caching, mount a writable directory at /cache for UID 10001, set XDG_CACHE_HOME=/cache and set OKTIN_OWL_REVISION to the exact 40-character checkpoint commit. Use a new revision for changed weights. Set RAYON_NUM_THREADS=2 to limit CPU quantization parallelism. The first launch prepares the cache. The server keeps the most recent image and visual prefix in memory until a different image arrives or the process exits.

The API exposes GET /health, GET /v1/models and non-streaming POST /v1/chat/completions. Use temperature zero. The server decodes greedily and accepts text or a single PNG or JPEG data URI. The GUI point and yes/no response contracts use early stopping and output validation. Arbitrary grammars, video and multi-image prompts are unsupported. Bind only on a trusted network. There is no authentication in this runner.

Run the CPU-side input and response tests with `cargo test --locked --manifest-path sidecars/oktin-owl/Cargo.toml --lib`. GPU inference needs a separate hardware run.
