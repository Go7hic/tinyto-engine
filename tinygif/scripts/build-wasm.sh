#!/usr/bin/env bash
# Build the browser SDK; use an absolute target directory across wasm-pack's cwd changes.
set -euo pipefail
TG_WASM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$TG_WASM_ROOT/wasm/target}"
mkdir -p "$CARGO_TARGET_DIR"
CARGO_TARGET_DIR="$(cd -- "$CARGO_TARGET_DIR" && pwd)"
export CARGO_TARGET_DIR
cd "$TG_WASM_ROOT/wasm"
wasm-pack build . --target web --release --out-dir pkg --out-name tinygif_wasm -- --locked
cp "$TG_WASM_ROOT/LICENSE" "$TG_WASM_ROOT/THIRD_PARTY_NOTICES.md" pkg/
python3 - <<'PY'
import json
from pathlib import Path
p = Path('pkg/package.json')
data = json.loads(p.read_text())
data['private'] = True
data['type'] = 'module'
data['main'] = data['module']
for name in ['LICENSE', 'THIRD_PARTY_NOTICES.md', 'README.md']:
    if name not in data['files']:
        data['files'].append(name)
p.write_text(json.dumps(data, indent=2) + '\n')
PY
