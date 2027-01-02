#!/bin/sh
# Run from the repository root with a resolved commit and absolute output path.
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
git archive "$1" -o "$dir/src.tar"
tar -xf "$dir/src.tar" -C "$dir"
cat scripts/cpu_regression/worker.rs >> "$dir/crates/oktin-core/src/cpu_engine/cpu_resident.rs"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
CARGO_TARGET_DIR=$(realpath -m "$CARGO_TARGET_DIR")
cd "$dir"
cargo test --locked --release -p oktin-core --lib --no-run --message-format=json-render-diagnostics > build.jsonl
python3 - "$2" <<'PY'
import json, shutil, sys
with open("build.jsonl") as stream:
    (binary,) = (row["executable"] for row in map(json.loads, stream)
                 if row.get("executable") and row["target"]["name"] == "oktin_core")
shutil.copy(binary, sys.argv[1])
PY
