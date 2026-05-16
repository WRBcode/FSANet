#!/usr/bin/env bash
#
# Reproduce the FSANet (Ours) row of Table II — zero-shot instance
# segmentation on COCO val2017 with Grounding DINO box prompts.
#
# Requires:
#   - checkpoints/groundingdino_swinb_cogcoor.pth
#   - checkpoints/fsanet_vit_h.pth
#   - data/coco/annotations/instances_val2017.json
#   - data/coco/val2017/*.jpg
#   - GroundingDINO installed (see README, step 2)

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
    --sam_hq_checkpoint checkpoints/fsanet_vit_h.pth \
    --use_sam_hq
