# FSANet

Official PyTorch implementation of the paper:

**FSANet: Frequency-Spatial Aware Network for Image Segmentation**
*Ruibo Wang, Ziyi Shen, Huaming Wu, Dong Liang, Kun Shang*

This repository provides the **COCO zero-shot instance segmentation demo** for FSANet — enough to reproduce the FSANet (Ours) row of Table II in the paper.

```
TABLE II — Zero-shot instance segmentation on COCO (Grounding DINO boxes)

Model               AP     AP_S   AP_M   AP_L   Learnable Params (M)
...
SAM-H               44.9   29.6   49.4   62.3   2446.00
HQ-SAM              45.9   28.8   50.1   64.0   6.10
FSANet (Ours)       46.2   28.9   50.7   64.5   6.20
```

The FSANet decoder freezes the SAM-H backbone and trains three small modules — **SPM** (structure prior), **DDAM** (dual-domain frequency + spatial) and **EEM** (boundary supervision) — for a total of ~6.2 M learnable parameters.

## Repository layout

```
.
├── segment_anything/         # FSANet model code (frozen SAM-H + FSA modules)
│   ├── build_sam_hq.py       # entrypoint: build_sam_hq(checkpoint=...)
│   ├── predictor.py          # SamPredictor with rcp_features support
│   └── modeling/
│       ├── mask_decoder_hq.py    # FSANet decoder (SPM ⊕ DDAM ⊕ HQ token)
│       ├── pn.py                 # SPM: Prior-Gated Feed-forward Network
│       ├── CRLP_mp.py            # CRA_m: max-pool channel-reduction attention
│       ├── ENMP_eca.py           # DDAM: FFT (FDFB) + SCConv (LSEB)
│       ├── image_encoder.py      # SAM ViT-H encoder (frozen)
│       ├── prompt_encoder.py     # SAM prompt encoder (frozen)
│       └── transformer.py        # two-way transformer (frozen)
├── eval_coco/
│   └── eval_coco.py          # Grounding DINO + FSANet COCO eval script
├── scripts/
│   └── run_coco_eval.sh      # one-shot eval launcher
├── requirements.txt
└── README.md
```

## Setup

### 1. Environment

```bash
conda create -n fsanet python=3.8 -y
conda activate fsanet
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 \
    --extra-index-url https://download.pytorch.org/whl/cu116
pip install -r requirements.txt
```

### 2. Grounding DINO

The COCO demo prompts FSANet with boxes from Grounding DINO (SwinB). Install Grounding DINO from the official repo:

```bash
git clone https://github.com/IDEA-Research/GroundingDINO.git
cd GroundingDINO
pip install -e .
cd ..
```

### 3. Checkpoints

Create a `checkpoints/` directory and download the following three files into it:

| File | Source |
|---|---|
| `groundingdino_swinb_cogcoor.pth` | [Hugging Face](https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swinb_cogcoor.pth) |
| `sam_vit_h_4b8939.pth` | [SAM official](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) |
| `fsanet_vit_h.pth` (FSANet weights, ~2.4 GB) | **[Google Drive — request access](https://drive.google.com/REPLACE_WITH_CKPT_LINK)** *(link to be filled in after upload)* |

After download:

```
checkpoints/
├── groundingdino_swinb_cogcoor.pth
├── sam_vit_h_4b8939.pth
└── fsanet_vit_h.pth
```

> The FSANet checkpoint corresponds to `our_sam_epoch_11.pth` referenced in the training logs. Only ~6.2 M parameters are FSANet-specific; the remaining storage is the frozen SAM-H backbone re-saved for convenience.

### 4. COCO data

Download COCO 2017 `val2017` images and `instances_val2017.json` annotations. Place them as:

```
data/coco/
├── annotations/instances_val2017.json
└── val2017/*.jpg
```

## Run the COCO eval

```bash
bash scripts/run_coco_eval.sh
```

Equivalent to:

```bash
GPU_ID=0 python eval_coco/eval_coco.py \
    -c GroundingDINO/groundingdino/config/GroundingDINO_SwinB.py \
    -p checkpoints/groundingdino_swinb_cogcoor.pth \
    --anno_path data/coco/annotations/instances_val2017.json \
    --image_dir data/coco/val2017/ \
    --sam_hq_checkpoint checkpoints/fsanet_vit_h.pth \
    --use_sam_hq
```

The script runs the full 5000-image COCO val split (~90 min on one RTX A6000). At the end you should see:

```
IoU metric: segm
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.462
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.289
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.507
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.645
```

— matching the FSANet (Ours) row of Table II.

## Method components

The three FSANet modules live in `segment_anything/modeling/` and are invoked by `MaskDecoderHQ`:

- **SPM — Structure Prior Module** (`pn.py`)
  - Builds a residue channel prior `I_S(h,w) = max_c I^c(h,w) - min_c I^c(h,w)` from the input image
  - Gates the ViT features through a prior-aware FFN so structural details survive the upsampling path
- **DDAM — Dual Domain Awareness Module**
  - `ENMP_eca.py::BidomainNonlinearMapping`: FDFB (FFT magnitude / phase processed by CBAM) ⊕ LSEB (SCConv spatial branch)
  - `CRLP_mp.py::Channel_Reduction_SelfAttention`: max-pool-based channel-reduction attention (CRA_m)
- **EEM — Edge Estimation Module**: a boundary BCE loss applied during training. Disabled at inference; not invoked by this eval script.

## SceneX dataset (partial release)

The paper introduces the **SceneX** dataset for non-ideal segmentation scenarios. We release a **public miniset** containing 2264 image / mask pairs:

- **Filename:** `SceneX-Mini.zip` (~530 MB)
- **Structure:** flat `im/00001.jpg` + `gt/00001.png` (5-digit IDs, deterministic shuffle)
- **No train / val split** — users may split as they see fit
- **No category labels** — file names are stripped of all origin metadata
- **sha256:** `360ba5d28beae7174965f694214115c8598cc0276ebb1b67743b553ab112c9d2`

The full 11k-image dataset described in the paper is **not** redistributed here because portions are sourced from third-party repositories with their own redistribution terms.

**To request access:**

1. Fill in the access form: **[Google Form](https://forms.google.com/REPLACE_WITH_FORM_LINK)** *(link to be filled in after Form creation)*
2. After your request is approved, you will receive the Google Drive link for `SceneX-Mini.zip`

By submitting the form you agree to: (a) use the data for non-commercial academic research only, (b) not redistribute the dataset, (c) cite our paper if used in publications.

## Citation

```bibtex
@article{wang2026fsanet,
  title={FSANet: Frequency-Spatial Aware Network for Image Segmentation},
  author={Wang, Ruibo and Shen, Ziyi and Wu, Huaming and Liang, Dong and Shang, Kun},
  year={2026}
}
```

## Acknowledgements

This code builds on [SAM](https://github.com/facebookresearch/segment-anything), [HQ-SAM](https://github.com/SysCV/sam-hq) and [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO). The DDAM frequency branch is inspired by *A Semi-supervised Nighttime Dehazing Baseline* (Cong et al., CVPR 2024); the SPM gating draws on *Efficient Frequency-Domain Image Deraining with Contrastive Regularization* (ECCV 2024). We thank the authors of these works.

## License

Code is released under the Apache 2.0 License (see `LICENSE`). The SceneX miniset is released under CC BY-NC 4.0 (see the dataset README inside the zip).
