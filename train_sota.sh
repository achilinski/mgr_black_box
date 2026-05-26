#!/bin/bash

echo "Starting SOTA Black-Box Adversarial Patch Training"
echo "--------------------------------------------------"
echo "Select the generation method:"
echo "1) Diffusion-based (SAP-DIFF style, DE on latent space)"
echo "2) Pixel-based (DE with dimensionality reduction)"
read -p "Choice (1/2): " choice

if [ "$choice" == "1" ]; then
    CONFIG="configs/sota_de_diffusion.yaml"
elif [ "$choice" == "2" ]; then
    CONFIG="configs/sota_de_pixel.yaml"
else
    echo "Invalid choice. Exiting."
    exit 1
fi

echo "Running training with config: $CONFIG"

if [ -f "venv/bin/python" ]; then
    PYTHON="venv/bin/python"
elif [ -f ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="python3"
fi

PYTHONPATH="src" $PYTHON -m bbps.train --config $CONFIG
