#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${CONFIG_PATH:-configs/train.yaml}"

echo "Starting training with config: ${CONFIG_PATH}"
python3 -m bbps.train --config "${CONFIG_PATH}"
