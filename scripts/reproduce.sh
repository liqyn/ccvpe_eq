#!/usr/bin/env bash
# Reproduces the reported test results from the released weights: download, evaluate, benchmark, tabulate.
set -euo pipefail
: "${CCVPE_EQ_DATA:?set CCVPE_EQ_DATA to the Lunar X-view root}"
: "${CCVPE_EQ_RESULTS:?set CCVPE_EQ_RESULTS to an output directory}"
cd "$(dirname "$0")/.."
URL=https://github.com/liqyn/ccvpe_eq/releases/download/v1.0

while read -r sum name || [ -n "${name:-}" ]; do
  [ -n "${name:-}" ] || continue
  dst="$CCVPE_EQ_RESULTS/${name%.pt}/best.pt"
  if [ ! -f "$dst" ]; then
    mkdir -p "$(dirname "$dst")"
    curl -fL --retry 3 -o "$dst.part" "$URL/$name"
    mv "$dst.part" "$dst"
  fi
  echo "$sum  $dst" | sha256sum -c --quiet
done < weights.sha256

python -m ccvpe_eq.eval ccvpe_eq/config/eval.yaml

if python -c "import tensorrt, onnx, onnxruntime" 2>/dev/null; then
  python -m ccvpe_eq.benchmark ccvpe_eq/config/full_320_rows.yaml \
    ccvpe_eq/config/variants/*.yaml
else
  echo "tensorrt or onnxruntime not installed (pip install -e '.[bench]'); skipping the speed benchmark" >&2
fi

python -m ccvpe_eq.tables ccvpe_eq/config/eval.yaml | tee "$CCVPE_EQ_RESULTS/tables.md"
