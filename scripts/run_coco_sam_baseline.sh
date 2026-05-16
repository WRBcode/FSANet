#!/usr/bin/env bash
#
# Reproduce the SAM-H baseline row of Table II — zero-shot instance
# segmentation on COCO val2017 with Grounding DINO box prompts and the
# *vanilla* SAM-H decoder (no FSANet modules, rcp_features disabled).
#
# Use the same eval_coco.py script as the FSANet eval but omit the
# `--use_sam_hq` flag so that build_sam (not build_sam_hq) is called.
#
# Requires:
#   - checkpoints/groundingdino_swinb_cogcoor.pth
#   - checkpoints/sam_vit_h_4b8939.pth
#   - data/coco/annotations/instances_val2017.json
#   - data/coco/val2017/*.jpg

set -euo pipefail

GPU_ID="${GPU_ID:-0}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

export TOKENIZERS_PARALLELISM=false

CUDA_VISIBLE_DEVICES=$GPU_ID python -u eval_coco/eval_coco.py \
    -c GroundingDINO/groundingdino/config/GroundingDINO_SwinB.py \
    -p checkpoints/groundingdino_swinb_cogcoor.pth \
    --anno_path data/coco/annotations/instances_val2017.json \
    --image_dir data/coco/val2017/ \
    --sam_checkpoint checkpoints/sam_vit_h_4b8939.pth
