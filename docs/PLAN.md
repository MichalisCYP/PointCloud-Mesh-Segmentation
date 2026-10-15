# Plan: state-of-the-art semantic segmentation of heritage meshes and point clouds

Scope: **semantic** segmentation (a class per face / point). Three state-of-the-art methods,
each tested on both modalities under one protocol per benchmark.

## Methods

| ID | Method | Kind | What it uses | Code location |
|---|---|---|---|---|
| **M1** | **SAM 3 multi-view** (+ region voting) | zero-shot, text-prompted | appearance (renders) | `segkit/methods/sam3_multiview.py` (exists) |
| **M2** | **Utonia** (Pointcept, PTv3 backbone), fine-tuned | supervised 3D | geometry + colour | `pointcloud/methods/utonia/` (replaces `ptv3_sonata/`) |
| **M3** | **DINOv3 multi-view features + classifier** | supervised, light | appearance (renders) | `segkit/methods/dinov3_probe.py` |

Meshes go through M2 by sampling points (with face index and texture colour) and voting labels back
onto faces, as the ANNFASS paper did. M1 and M3 render the textured mesh directly.

## Benchmarks and protocol

| | Mesh: **ANNFASS** | Point cloud: **ArCH** |
|---|---|---|
| Data | 30 buildings, ready (`data/ground_truth/annfass/`) | to download into `data/raw/ArCH/` |
| Split | paper split: 20 train / 10 test; we hold out 4 train buildings as **validation** for tuning | official ArCH train/test scenes from Matrone et al. 2020 (`docs/papers/`); validation from train |
| Classes | 16 (`classes/annfass.json`) | 10 (`classes/arch.json`) |
| Metrics | accuracy, part IoU, shape IoU (paper protocol) | mIoU, overall accuracy, per-class IoU |
| Reference | MID-FC fine-tuned: 68.5 / 28.0 / 24.8 | best published ≈ 56 mIoU (DSC-Net 2024, protocol differs) |

Fairness rules: tune only on validation; run the test split **once** per final configuration;
same classes and points for all methods; M1 uses no labels, M2/M3 only the train split.

## Phases

| # | Phase | Work | Output | Estimate |
|---|---|---|---|---|
| 0 | **M1 baseline on ANNFASS** | full 10-building run (in progress) | first comparison with the paper | today |
| 1 | **M1 improved** | vote per face/region instead of per point; fill undetermined from neighbours; per-class prompts tuned on validation | M1 final on ANNFASS | 1 day |
| 2 | **M3 on ANNFASS** | render train/val/test buildings, lift DINOv3 patch features to points (same z-buffer as M1), train a small MLP on train, tune on val | M3 on ANNFASS | 1–2 days |
| 3 | **M2 on ANNFASS** | Pointcept + Utonia in WSL2 (Ubuntu is installed); convert buildings to Pointcept format; linear probe → decoder → full fine-tune, pick on val | M2 on ANNFASS | 2–4 days (environment is the risk) |
| 4 | **ArCH** | download, `pointcloud/datasets/arch/` (split, ground truth), run M1–M3 | point-cloud table | 2–3 days after data |
| 5 | **Report** | per-benchmark tables, per-class IoU, qualitative figures, runtime/VRAM | `docs/EXPERIMENTS.md` + figures | 1 day |

## Needed from you

1. **ArCH data**: access via <https://archdataset.polito.it> (registration likely); put it in `data/raw/ArCH/`.
2. **DINOv3 weights**: gated on Hugging Face like SAM 3; request access with the same account.
3. OK to use **WSL2** for Pointcept (Windows-native builds of its CUDA extensions are unreliable).

## Hardware notes

Quadro RTX 6000 (Turing, 24 GB): no FlashAttention, so Utonia/PTv3 run with `enable_flash=False`
(slower, same accuracy); bf16 is emulated. SAM 3: ~5 min per ANNFASS building.
