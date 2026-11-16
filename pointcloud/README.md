# Point cloud segmentation

| Folder | |
|---|---|
| `datasets/arch/` | ArCH benchmark: official split (15 train / 2 test), 5-fold site-grouped CV folds, ground-truth builder |
| `methods/sam3_multiview/` | zero-shot SAM 3 multi-view; `results/` also holds our own scans (Agios Savvas, Paphos 56-7) |
| `methods/dinov3_probe/`, `utonia_probe/`, `fusion_probe/` | frozen features + small classifier |
| `methods/utonia_finetune/` | Utonia fine-tuned end to end (best on ArCH); `tools/apply_finetuned.py` runs it on any scan |
| `methods/ptv3_sonata/` | supervised Point Transformer V3 + Sonata (Pointcept); configs only, not run |
| `notebooks/arch_benchmark.ipynb` | full ArCH comparison, plus our own scans (section 6) |

Own scans in `data/raw/` (no ground truth, visual checks only): `AgiosSavvas.e57` (Nicosia building block,
57.4 M points) and `51_030413_3235_Paphos_56_7_local_1Cm_merged.e57` (two houses and a garden in Paphos with
their interiors, 84.9 M points).

Point cloud inputs: `.e57 .las .laz .ply .txt`. Colour (RGB) matters a lot for the image-based method;
scans without RGB fall back to intensity as grey.
