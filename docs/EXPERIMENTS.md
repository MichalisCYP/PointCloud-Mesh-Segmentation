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

## Fixes that changed results

- Mesh texture colours were dropped (glTF PBR material) → fixed before the mosque runs.
- Points with no detection were assigned class 0 ("arch") → now undetermined. Mosque "arch" 297 K → 12 K points; Agios Savvas "arch" 52% → <0.1%.
- Mesh sampling was unseeded, so `--relabel` mismatched points → seeded.

## ANNFASS benchmark (mesh, 16 classes, paper protocol)

| Date | Method | Buildings | Accuracy | Shape IoU | Part IoU | Notes |
|---|---|---|---|---|---|---|
| — | MID-FC fine-tuned (paper) | 10 test | 68.5 | 24.8 | 28.0 | reference |
| 2026-10-15 | **sam3_multiview** (SAM 3, zero-shot), orbit 36 views | **10 test** | **55.2** | **26.7** | **22.2** | per-part: dome 58.8, tower 58.1, wall 50.7, roof 50.3, stairs 39.6, floor 24.9, window 23.6, arch 16.5, column 10.3, door 9.6, shutters 6.8, railings 6.3, ornament 0.2, beams/buttress/canopy 0. Weakest building: 30 Nicolaou (21.5% acc, mostly undetermined). |
| 2026-10-15 | **M2 utonia_probe** (Utonia, frozen, fp16): 80 K points per building (xyz, texture colour, face normal; buildings rescaled to a 30-unit diagonal), MLP trained on 20 train buildings (40 K points each) | **10 test** | **68.2** | **30.7** | **22.9** | Per class IoU: floor 77.0, roof 62.7, wall 62.3, door 32.1, window 27.5, dome 25.0, railings 20.8, arch 20.1, tower 10.3, column 9.3, stairs 9.0, beams 5.0, shutters 3.9, ornament 0.6, buttress/canopy 0. Best accuracy of the three, near the paper; strong on large geometric classes, weak on towers/ornament that appearance methods get. |
| 2026-10-15 | **M3 dinov3_probe with DINOv2-L** (DINOv3 access pending): 36 orbit views at 1008 px, patch features lifted to 300 K points, MLP trained on 20 train buildings (40 K points each) | **10 test** | **63.9** | **30.7** | **23.2** | Per class IoU: tower 70.7, roof 60.0, wall 58.1, ornament 36.0, window 34.9, door 20.1, dome 19.6, arch 19.5, floor 19.3, column 15.7, shutters 9.1, beams 3.9, stairs 2.7, railings 1.5, buttress 0.7, canopy 0. Learns expert conventions (ornament, door, window) but loses rare classes (dome, stairs) that M1 gets by name. |
| 2026-10-15 | **M1 sam3_multiview** (zero-shot), orbit 36 views, threshold 0.4, min-score 0.05 | **10 test** | **55.2** | **26.7** | **22.2** | Per class IoU: dome 58.8, tower 58.1, wall 50.7, roof 50.3, stairs 39.6, floor 24.9, window 23.6, arch 16.5, column 10.3, door 9.6, shutters 6.8, railings 6.3, ornament 0.2, beams/buttress/canopy 0. Per building acc: 15 Paphos Gate 72.8, 23 portico 71.1, 14 Stavros 68.0, 04 Hodegetria 63.0, 19 Parthenagogeio 59.5, 03 Armenian 52.9, 02 Panagia 47.9, 11 Hadjigeorgakis 47.7, 25 Strovolos I 46.3, 30 Nicolaou 21.5. Undetermined points count as errors. |
| 2026-10-12 | sam3_multiview, orbit 36 views | 02 + 14 | 57.9 | 37.8 | 30.5 | partial (2 of 10). |
| 2026-10-12 | sam3_multiview, orbit 36 views | 14 only | 68.0 | 43.6 | 43.6 | not comparable yet (1 building). Column 0 IoU: experts label wall buttresses as column. 24% of points left undetermined count as errors. |

Full 10-building run completed 2026-10-15.
