#!/usr/bin/env bash
# Full step-3 run on whatever FraudBench data has been downloaded to data/raw/FraudBench.
# Every step skips work that's already done (cached normalized images and embeddings), so it's safe to re-run.
#   BACKBONES="clip-vit-b16 clip-vit-l14" scripts/run_step3.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
BACKBONES=${BACKBONES:-"clip-vit-b16 clip-vit-l14"}

$PY -m pipeline intake                     # manifest + custody log
$PY -m pipeline screen > /dev/null         # metadata signals, needed for the full-pipeline analysis
$PY -m pipeline normalize                  # identical re-encode, removes the format/size shortcut
$PY -m pipeline split                      # grouped 70/15/15
for bb in $BACKBONES; do
  $PY -m pipeline embed --backbone "$bb" --robustness
  $PY -m pipeline train-probe --backbone "$bb"
done
$PY -m pipeline report
