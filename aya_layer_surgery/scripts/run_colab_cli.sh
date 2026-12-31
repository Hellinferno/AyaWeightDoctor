#!/usr/bin/env bash
# Launch Aya Layer Surgery on Google Colab via Colab CLI (Linux / WSL / macOS)
#
# Usage:
#   ./scripts/run_colab_cli.sh [config_yaml] [stage] [drive_output_dir]
# Example:
#   ./scripts/run_colab_cli.sh configs/t4_16gb_8b.yaml all /content/drive/MyDrive/aya_surgery/runs/aya_8b

set -euo pipefail

CONFIG="${1:-configs/t4_16gb_8b.yaml}"
STAGE="${2:-all}"
OUTPUT_DIR="${3:-/content/drive/MyDrive/aya_surgery/runs/$(basename "${CONFIG}" .yaml)}"

echo "=== Aya Layer Surgery — Colab CLI Launcher ==="
echo "Config     : ${CONFIG}"
echo "Stage      : ${STAGE}"
echo "Output Dir : ${OUTPUT_DIR}"

if command -v colab-cli >/dev/null 2>&1; then
  echo "[1/2] Opening notebook via colab-cli..."
  colab-cli open-nb notebooks/colab_layer_surgery.ipynb
elif command -v google-colab-cli >/dev/null 2>&1; then
  echo "[1/2] Executing via google-colab-cli..."
  google-colab-cli run \
    --notebook notebooks/colab_layer_surgery.ipynb \
    --env CONFIG_FILE="${CONFIG}" \
    --env RUN_OUTPUT_DIR="${OUTPUT_DIR}"
else
  echo "Colab CLI not found in PATH. Run the following inside your Colab runtime shell:"
  echo ""
  echo "  unzip -o aya_layer_surgery_colab.zip -d /content/aya_layer_surgery"
  echo "  cd /content/aya_layer_surgery"
  echo "  pip install -q -r requirements.txt"
  echo "  python scripts/run_pipeline.py --config ${CONFIG} --stage ${STAGE} --resume --output-dir ${OUTPUT_DIR}"
fi
