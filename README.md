# FSANet

Official PyTorch **inference** repository for the paper:

**FSANet: Frequency-Spatial Aware Network for Image Segmentation**
*Ruibo Wang, Ziyi Shen, Huaming Wu, Dong Liang, Kun Shang*

This repo lets you **reproduce the COCO row of Table II** of the paper. It contains:

- The FSANet inference code (frozen SAM-H backbone + SPM / DDAM / EEM modules)
- The Grounding DINO + SAM zero-shot COCO eval script (drop-in support for both vanilla SAM-H and FSANet)
- Two one-shot launchers — one for SAM-H baseline, one for FSANet
- Access instructions for the FSANet checkpoint and the SceneX-Mini dataset

> Training code is **not** included. Only the pieces needed to run inference and reproduce the COCO numbers are released here.

## Headline result — Table II row (verified on RTX A6000)

Both rows are produced by `eval_coco/eval_coco.py` on COCO val2017 (5000 images), prompted with Grounding DINO SwinB boxes. Same script, same data, only the checkpoint and the `--use_sam_hq` flag differ.

| Model            | AP       | AP_S     | AP_M     | AP_L     | Learnable Params (M) |
|------------------|----------|----------|----------|----------|----------------------|
| SAM-H (baseline) | **44.9** | 29.6     | 49.4     | 62.3     | 2446.00              |
| FSANet (ours)    | **46.2** | 28.9     | **50.7** | **64.5** | **6.20**             |

> FSANet adds ~0.1 M trainable parameters on top of HQ-SAM's 6.10 M (paper Table II). The SAM-H column re-uses the public 4b8939 checkpoint; FSANet uses our `fsanet_vit_h.pth` (= training epoch 11).

## Repository layout

```
.
├── segment_anything/         # FSANet model code (frozen SAM-H + FSA modules)
│   ├── build_sam.py          # vanilla SAM-H builder (baseline)
│   ├── build_sam_hq.py       # FSANet builder (HQ-output token + FSA decoder)
│   ├── predictor.py          # SamPredictor (forwards rcp_features only for FSANet)
│   └── modeling/
│       ├── mask_decoder.py       # vanilla SAM decoder (baseline)
│       ├── mask_decoder_hq.py    # FSANet decoder (SPM ⊕ DDAM ⊕ HQ token)
│       ├── pn.py                 # SPM: Prior-Gated Feed-forward Network
│       ├── CRLP_mp.py            # CRA_m: max-pool channel-reduction attention
│       ├── ENMP_eca.py           # DDAM: FFT (FDFB) + SCConv (LSEB)
│       ├── image_encoder.py      # SAM ViT-H encoder (frozen)
│       ├── prompt_encoder.py     # SAM prompt encoder (frozen)
│       └── transformer.py        # two-way transformer (frozen)
├── eval_coco/
│   └── eval_coco.py          # Grounding DINO + (SAM | FSANet) COCO eval script
├── scripts/
│   ├── run_coco_eval.sh          # one-shot launcher → FSANet (uses --use_sam_hq)
│   └── run_coco_sam_baseline.sh  # one-shot launcher → vanilla SAM-H
├── environment.yml           # conda env spec (PyTorch 1.13.1 + cu116)
├── requirements.txt          # pip-only equivalent
└── README.md
```

## Environment

### Option A — `environment.yml`

```bash
conda env create -f environment.yml
conda activate fsanet
```

### Option B — manual

```bash
conda create -n fsanet python=3.8 -y
conda activate fsanet
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 \
    --extra-index-url https://download.pytorch.org/whl/cu116
pip install -r requirements.txt
```

Hardware actually used for the verification runs:

- **GPU:** NVIDIA RTX A6000 (48 GB) — any GPU with ≥ 12 GB VRAM should suffice for batch_size=1 inference
- **OS:** Ubuntu 20.04, driver 575.x
- **CUDA runtime:** 11.6 (via the `+cu116` wheels)
- **End-to-end COCO eval wall-clock:** ~ 95 min for FSANet, ~ 85 min for SAM-H baseline (single A6000, num_workers=4)

## Grounding DINO

The COCO eval prompts SAM / FSANet with boxes from Grounding DINO (SwinB). Install it from upstream:

```bash
git clone https://github.com/IDEA-Research/GroundingDINO.git
cd GroundingDINO
pip install -e .
cd ..
```

## Checkpoints

Create a `checkpoints/` directory and download three files into it:

| File | Size | Source |
|---|---|---|
| `groundingdino_swinb_cogcoor.pth` | 938 MB | <https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swinb_cogcoor.pth> |
| `sam_vit_h_4b8939.pth`            | 2.4 GB | <https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth> |
| `fsanet_vit_h.pth` (FSANet ours)  | 2.4 GB | **[Google Drive — request access](https://drive.google.com/REPLACE_WITH_CKPT_LINK)** *(to be filled in after upload)* |

Resulting layout:

```
checkpoints/
├── groundingdino_swinb_cogcoor.pth
├── sam_vit_h_4b8939.pth
└── fsanet_vit_h.pth
```

> `fsanet_vit_h.pth` corresponds to training epoch 11 (lr decay at epoch 10, total 12 epochs). Only ~ 6.2 M parameters are FSANet-specific; the file size is dominated by the frozen SAM-H backbone re-saved for convenience.

## COCO data

Download COCO 2017 `val2017` images and `instances_val2017.json` annotations from <https://cocodataset.org/#download>:

```
data/coco/
├── annotations/instances_val2017.json
└── val2017/*.jpg   # 5000 images
```

## Reproduce — step by step

### 1) FSANet (ours) → expect **AP 46.2**

```bash
bash scripts/run_coco_eval.sh
```

Equivalent direct command:

```bash
GPU_ID=0 python -u eval_coco/eval_coco.py \
    -c GroundingDINO/groundingdino/config/GroundingDINO_SwinB.py \
    -p checkpoints/groundingdino_swinb_cogcoor.pth \
    --anno_path data/coco/annotations/instances_val2017.json \
    --image_dir data/coco/val2017/ \
    --sam_hq_checkpoint checkpoints/fsanet_vit_h.pth \
    --use_sam_hq
```

Expected tail:

```
IoU metric: segm
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.462
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.289
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.507
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.645
```

### 2) SAM-H baseline → expect **AP 44.9**

```bash
bash scripts/run_coco_sam_baseline.sh
```

Equivalent direct command (note: no `--use_sam_hq`, no FSANet checkpoint, no `rcp_features`):

```bash
GPU_ID=0 python -u eval_coco/eval_coco.py \
    -c GroundingDINO/groundingdino/config/GroundingDINO_SwinB.py \
    -p checkpoints/groundingdino_swinb_cogcoor.pth \
    --anno_path data/coco/annotations/instances_val2017.json \
    --image_dir data/coco/val2017/ \
    --sam_checkpoint checkpoints/sam_vit_h_4b8939.pth
```

Expected tail:

```
IoU metric: segm
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.449
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.296
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.494
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.623
```

### What's actually different between the two runs

| Step                | SAM-H baseline                | FSANet                            |
|---------------------|-------------------------------|-----------------------------------|
| `build_sam_*`       | `build_sam` (vanilla)         | `build_sam_hq` (FSANet decoder)   |
| Mask decoder        | `MaskDecoder`                 | `MaskDecoderHQ` + SPM + DDAM      |
| RCP features        | not computed, not passed      | computed from image, passed in    |
| Output composition  | SAM mask token only           | SAM mask token + HQ token         |
| Trainable params    | 0 (frozen)                    | ~ 6.2 M (decoder-only)            |
| Checkpoint          | `sam_vit_h_4b8939.pth`        | `fsanet_vit_h.pth`                |

Same Grounding DINO boxes, same COCO val split, same evaluator, deterministic inference → the gap between the two numbers is attributable to the FSANet decoder alone.

## What the FSANet modules do

All three modules live in `segment_anything/modeling/` and are invoked by `MaskDecoderHQ`:

- **SPM — Structure Prior Module** (`pn.py`)
  - Computes the residue channel prior `I_S(h,w) = max_c I^c(h,w) - min_c I^c(h,w)` from the raw RGB image (done in the dataloader as `rcp`)
  - Gates the ViT features through a Prior-Gated Feed-forward Network so structural detail survives the upsampling path
- **DDAM — Dual Domain Awareness Module**
  - `ENMP_eca.py::BidomainNonlinearMapping`: FDFB (FFT magnitude / phase processed by CBAM) ⊕ LSEB (SCConv spatial branch)
  - `CRLP_mp.py::Channel_Reduction_SelfAttention`: max-pool-based channel-reduction attention (CRA_m)
- **EEM — Edge Estimation Module**: a boundary BCE loss applied at *training* time; disabled and unused by this eval pipeline.

## SceneX dataset (partial release)

The paper introduces the **SceneX** dataset for non-ideal segmentation scenarios. We release a **public miniset** containing 2264 image / mask pairs:

- **Filename:** `SceneX-Mini.zip` (~ 530 MB)
- **Structure:** flat `im/00001.jpg` + `gt/00001.png` (5-digit IDs, deterministic shuffle, seed = 42)
- **No train / val split** — users may split as they see fit
- **No category labels** — file names are stripped of all origin metadata
- **sha256:** `360ba5d28beae7174965f694214115c8598cc0276ebb1b67743b553ab112c9d2`

The full 11k-image dataset described in the paper is **not** redistributed here because portions are sourced from third-party repositories with their own redistribution terms.

**To request access:**

1. Fill in the access form: **[Google Form](https://forms.google.com/REPLACE_WITH_FORM_LINK)** *(to be filled in after Form creation)*
2. Once approved you will receive the Google Drive link for `SceneX-Mini.zip`

By submitting the form you agree to (a) use the data for non-commercial academic research only, (b) not redistribute the dataset, (c) cite our paper if used in publications.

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
