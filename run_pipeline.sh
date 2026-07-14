#!/bin/bash
set -e

echo "========================================"
echo " Starting Hindi SLM Pipeline"
echo "========================================"

PIPELINE_START=$(date +%s)

echo "[1/4] Installing dependencies..."
pip install -q -r requirements.txt

echo "[2/4] Running Data Preparation..."
python src/data_prep.py

echo "[3/4] Running Model Training..."
python src/train.py

echo "[4/4] Running Inference Tests..."
python src/inference.py

PIPELINE_END=$(date +%s)
TOTAL_RUNTIME=$((PIPELINE_END - PIPELINE_START))

echo "========================================"
echo " Pipeline Complete!"
echo " Total Execution Time: $((TOTAL_RUNTIME / 60)) minutes and $((TOTAL_RUNTIME % 60)) seconds."
echo "========================================"
