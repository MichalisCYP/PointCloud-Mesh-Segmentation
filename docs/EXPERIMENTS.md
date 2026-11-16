# Experiment log

One row per run worth keeping. Results live in `<mesh|pointcloud>/methods/<method>/results/<run>/` (git-ignored); `run.json` there has the exact options.

## Ground truth status

ANNFASS ground truth prepared for the 10 test buildings (`mesh/datasets/annfass/`). Reference to beat (ANNFASS paper, Artopoulos et al. 2023, 16 classes, 10 test buildings, fine-tuned MID-FC): **accuracy 68.5, shape IoU 24.8, part IoU 28.0**.

## Runs

| Date | Method | Input | Classes | Options | Outcome |
|---|---|---|---|---|---|
| 2026-10-12 | sam3_multiview | StavrosMisirikou.fbx (mosque mesh, 2,136 faces, textured) | arch | orbit, 36 views | Dome, roof, walls, doors/windows, cornices found. Run `StavrosMisirikou_arch`. |
| 2026-10-12 | sam3_multiview | StavrosMisirikou.fbx | annfass | orbit, 36 views | Minaret→tower, dome, roof, wall, window, door, arch over entrance. Ground plate→floor. Run `StavrosMisirikou_annfass`. |
| 2026-10-12 | sam3_multiview | AgiosSavvas.e57 (57.4 M pts, 1 scan, RGB, building block exterior) | annfass | orbit, zoom 1.8, 36 views | Roofs, walls, windows, garage doors, balcony railings good. 54% undetermined (street, clutter, some missed walls); 47% of rendered points unseen. Run `AgiosSavvas_annfass`. |
| 2026-11-16 | utonia_finetune (ArCH model, `tools/apply_finetuned.py`) | AgiosSavvas.e57 | arch | 200 K points, normals estimated (k=16) | All points labelled (wall 42%, floor 21%, other 17%, roof 10%). Pitched roofs, walls, street, window/door pattern right; many flat roofs and terraces become floor, courtyards mostly other, stray vault patches. 75 s. Run `AgiosSavvas_arch`. |
| 2026-11-16 | sam3_multiview | 51_030413_3235_Paphos_56_7_local_1Cm_merged.e57 (84.9 M pts, 1 merged scan, RGB, 51 x 46 x 13 m, two houses + garden, interiors scanned) | annfass | orbit, zoom 1.8, 36 views | Roofs, walls, windows, doors, porch columns, front steps clean from outside. 28% undetermined (garden, vegetation). 53% of rendered points unseen: interiors copy the roof label, so roof (29%) is inflated. Run `51_..._merged_annfass`. |
| 2026-11-16 | utonia_finetune (ArCH model) | same Paphos scan | arch | 200 K points, normals estimated (the file's stored normals do not match the surfaces) | Wall 36%, floor 33%, other 17%. Outside: roofs, walls, windows, ground right; garden objects other; chimneys become column. Interiors labelled by shape (mostly wall, floor). 97 s. Run `51_..._merged_arch`. |

## Fixes that changed results

- Mesh texture colours were dropped (glTF PBR material) → fixed before the mosque runs.
- Points with no detection were assigned class 0 ("arch") → now undetermined. Mosque "arch" 297 K → 12 K points; Agios Savvas "arch" 52% → <0.1%.
- Mesh sampling was unseeded, so `--relabel` mismatched points → seeded.

## ANNFASS benchmark (mesh, 16 classes, paper protocol)

| Date | Method | Buildings | Accuracy | Shape IoU | Part IoU | Notes |
|---|---|---|---|---|---|---|
| — | MID-FC fine-tuned (paper) | 10 test | 68.5 | 24.8 | 28.0 | reference |
| 2026-10-15 | **sam3_multiview** (SAM 3, zero-shot), orbit 36 views | **10 test** | **55.2** | **26.7** | **22.2** | per-part: dome 58.8, tower 58.1, wall 50.7, roof 50.3, stairs 39.6, floor 24.9, window 23.6, arch 16.5, column 10.3, door 9.6, shutters 6.8, railings 6.3, ornament 0.2, beams/buttress/canopy 0. Weakest building: 30 Nicolaou (21.5% acc, mostly undetermined). |
| 2026-10-16 | **M4 fusion_probe** (DINOv2-L + Utonia features on the same 120 K points per building, one MLP) | **10 test** | **70.7** | **37.5** | **28.8** | **Best; beats the paper on all three metrics.** |
| 2026-10-15 | **M2 utonia_probe** (Utonia, frozen, fp16): 80 K points per building (xyz, texture colour, face normal; buildings rescaled to a 30-unit diagonal), MLP trained on 20 train buildings (40 K points each) | **10 test** | **68.2** | **30.7** | **22.9** | Per class IoU: floor 77.0, roof 62.7, wall 62.3, door 32.1, window 27.5, dome 25.0, railings 20.8, arch 20.1, tower 10.3, column 9.3, stairs 9.0, beams 5.0, shutters 3.9, ornament 0.6, buttress/canopy 0. Best accuracy of the three, near the paper; strong on large geometric classes, weak on towers/ornament that appearance methods get. |
| 2026-10-15 | **M3 dinov3_probe with DINOv2-L** (DINOv3 access pending): 36 orbit views at 1008 px, patch features lifted to 300 K points, MLP trained on 20 train buildings (40 K points each) | **10 test** | **63.9** | **30.7** | **23.2** | Per class IoU: tower 70.7, roof 60.0, wall 58.1, ornament 36.0, window 34.9, door 20.1, dome 19.6, arch 19.5, floor 19.3, column 15.7, shutters 9.1, beams 3.9, stairs 2.7, railings 1.5, buttress 0.7, canopy 0. Learns expert conventions (ornament, door, window) but loses rare classes (dome, stairs) that M1 gets by name. |
| 2026-10-15 | **M1 sam3_multiview** (zero-shot), orbit 36 views, threshold 0.4, min-score 0.05 | **10 test** | **55.2** | **26.7** | **22.2** | Per class IoU: dome 58.8, tower 58.1, wall 50.7, roof 50.3, stairs 39.6, floor 24.9, window 23.6, arch 16.5, column 10.3, door 9.6, shutters 6.8, railings 6.3, ornament 0.2, beams/buttress/canopy 0. Per building acc: 15 Paphos Gate 72.8, 23 portico 71.1, 14 Stavros 68.0, 04 Hodegetria 63.0, 19 Parthenagogeio 59.5, 03 Armenian 52.9, 02 Panagia 47.9, 11 Hadjigeorgakis 47.7, 25 Strovolos I 46.3, 30 Nicolaou 21.5. Undetermined points count as errors. |
| 2026-10-12 | sam3_multiview, orbit 36 views | 02 + 14 | 57.9 | 37.8 | 30.5 | partial (2 of 10). |
| 2026-10-12 | sam3_multiview, orbit 36 views | 14 only | 68.0 | 43.6 | 43.6 | not comparable yet (1 building). Column 0 IoU: experts label wall buttresses as column. 24% of points left undetermined count as errors. |

Full 10-building run completed 2026-10-15.

## ArCH benchmark (point cloud, 10 classes, official split: 15 train / 2 test scenes, all test points)

| Date | Method | OA | mIoU | Per-class IoU (arch, column, moldings, floor, door_window, wall, stairs, vault, roof, other) | Notes |
|---|---|---|---|---|---|
| — | DSC-Net (2024, published) | — | 55.8 | — | reference; protocol may differ |
| 2026-10-16 | fusion_probe (DINOv2-L + Utonia, 200 K points/scene) | 81.5 | 53.9 | 33.3, 64.5, 22.1, 75.0, 30.0, 75.2, 56.5, 83.6, 87.4, 11.0 | no gain over Utonia on point clouds |
| 2026-10-16 | **utonia_probe** (Utonia frozen, 200 K points/scene, MLP on 15 train scenes) | **81.1** | **56.5** | 35.1, 73.9, 17.6, 76.3, 37.2, 73.9, 65.7, 84.1, 86.0, 15.7 | best; ~1 min total run |
| 2026-10-16 | dinov3_probe with DINOv2-L (36 orbit views, 300 K points/scene) | 57.6 | 26.2 | 5.9, 23.7, 16.1, 40.3, 8.9, 54.6, 21.5, 27.9, 60.1, 3.1 | orbit views miss interiors (vaults, floors) |
| 2026-10-16 | sam3_multiview (zero-shot, `--views both`, classes/arch.json prompts) | 37.1 | 19.0 | 4.4, 25.1, 2.4, 0.9, 11.2, 35.6, 23.5, 1.6, 80.1, 5.2 | roofs excellent; vaults/floors/moldings nearly missed |

## Qualitative figures

Ground truth | SAM 3 | DINO | Utonia, same points, cameras and colours, two opposite views per item (`tools/compare_figure.py`):

- Meshes (ANNFASS): `docs/figures/annfass/<building>.jpg` (10), legend `docs/figures/annfass/legend.png`
- Point clouds (ArCH): `docs/figures/arch/<scene>.jpg` (2), legend `docs/figures/arch/legend.png`

What they show: Utonia follows the ground truth most closely on both modalities; SAM 3 is best on iconic visual elements (domes, minarets, roofs) but leaves large undetermined areas on some buildings (30 Nicolaou) and misses interior vaults on ArCH; DINO confuses roofs with walls/vaults; all three miss elements whose label is a convention rather than an appearance (ANNFASS buttresses labelled as column).

## Own scans: qualitative comparison (no ground truth)

`tools/own_scan_figure.py` renders original colours | SAM 3 | Utonia fine-tuned on ArCH from the same cameras, with
each method's legend: `docs/figures/own_scans/AgiosSavvas.jpg` and
`docs/figures/own_scans/51_030413_3235_Paphos_56_7_local_1Cm_merged.jpg`. The Paphos figure adds a cut-away row
(points below 2.2 m above ground): the fine-tuned model draws the interior room layout (floor, walls, furniture as
other); SAM 3's outside cameras never see the interiors, which carry labels copied from outside (roof, window,
door). Outside, SAM 3 is more specific (windows, doors, steps, porch columns) but leaves the garden undetermined.

## ArCH 5-fold cross-validation (all 17 scenes, folds grouped by site: `pointcloud/datasets/arch/cv_folds.json`)

| Date | Method | OA | mIoU | Notes |
|---|---|---|---|---|
| 2026-10-16 | utonia_probe | 76.1 | 51.9 | best |
| 2026-10-16 | fusion_probe | 75.8 | 51.4 | tie with Utonia |
| 2026-10-16 | dinov3_probe (DINOv2-L) | 50.4 | 21.9 | |
| 2026-10-16 | sam3_multiview (zero-shot, all 17 scenes) | 35.6 | 24.0 | roof 65.8; vault 19.2, floor 16.4, moldings 3.3 |

Confusion matrices for all official runs are stored in the eval JSON files and plotted in the notebooks.
SAM 3 rerun check (building 14, NumPy 2 vs 1 environment): 91.9% of point labels identical (GPU nondeterminism on borderline points), score unchanged (67.9 vs 68.0 accuracy).

## Utonia fine-tuned end to end (`segkit/methods/utonia_finetune.py`, overnight run 2026-11-13)

Encoder + MLP head trained together on the training split only; fixed length, no tuning on test. AdamW (lr 1e-4
encoder, 1e-3 head, weight decay 0.02), 200 warm-up steps then cosine, fp16, 2 crops per update. Sphere crops of
neighbouring points (no FlashAttention on Turing): started at 16 K points (ArCH) / 10 K (ANNFASS), shrunk 20% on each
out-of-memory error, ending at 6.4 to 12.8 K. Runner: `tools/overnight_finetune.ps1`.

| Benchmark | Steps | Acc / OA | Shape IoU / scene IoU | Part IoU / mIoU | Train time | Peak VRAM |
|---|---|---|---|---|---|---|
| ANNFASS official (10 test buildings) | 5000 | **73.1** | **45.3** | **38.2** | 93 min | 21.8 GB |
| ArCH official (2 test scenes) | 5000 | **85.3** | **65.1** | **64.9** | 93 min | 21.6 GB |
| ArCH 5-fold CV (17 scenes) | 3000/fold | **78.9** | **52.0** | **55.2** | 284 min | 22.0 GB |

Best method on all three benchmarks. ANNFASS per class vs the Utonia probe: railings 72.9 (20.8), tower 51.1 (10.3),
stairs 38.8 (9.0), beams 30.8 (5.0), window 48.8 (27.5); buttress and canopy still 0. ArCH official: moldings 46.5
(17.6), other 42.6 (15.7). ArCH CV: stairs drops to 17.6 (probe 35.4). Single run, seed 0.

## Paphos 56-7 with BIM ground truth (`pointcloud/datasets/paphos_bim`, 2026-11-16)

The two houses' IFC models (`data/raw/ifc/51_030413_3235_Paphos_55.ifc`, `51_030413_1304_Paphos_59.ifc`, one shared
frame) aligned to the scan automatically: roof-height rotation search, ICP, then height from floors and position from
walls. Fit (building elements within 10 cm of an 8 M scan sample): Paphos_55 69%, Paphos_59 49%. Scan cut per house
(footprint + 1.5 m); each point takes the class of the nearest model surface within 5 cm on its visible side
(classes/bim.json). Labelled: Paphos_59 55% of 34.3 M points, Paphos_55 60% of 32.7 M; the rest (furniture, clutter,
model/building differences) is not scored. Predictions on the whole scan mapped onto `bim` classes
(`tools/map_predictions.py`, `pointcloud/datasets/paphos_bim/mapping.json`).

| Method | OA | mIoU | Inside OA | Inside mIoU | Outside OA | Outside mIoU |
|---|---|---|---|---|---|---|
| sam3_multiview (zero-shot, ANNFASS classes) | 38.0 | 15.6 | 19.2 | 6.9 | 64.7 | 32.7 |
| utonia_finetune (ArCH model, ArCH classes) | **62.8** | **29.5** | **61.6** | **18.9** | 64.5 | 29.5 |

Inside = within the roof footprint shrunk by 1 m, roof points excluded (`tools/score_regions.py`; undetermined predictions count as wrong). Outside, both methods are level; inside,
SAM 3 fails (its outside cameras never see the rooms) while the fine-tuned model keeps its accuracy. The fine-tuned
model calls 86% of ceilings *floor*: ArCH has no flat-ceiling class (only vault), so it has never learned one.

Figures: `docs/figures/paphos_bim/<house>.jpg` (`tools/bim_figure.py`): scan colours, BIM ground truth, SAM 3, fine-tuned;
outside and ground-floor cut-away by class, then right / wrong.
