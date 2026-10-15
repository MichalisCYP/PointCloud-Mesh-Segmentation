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
| 2026-10-12 | sam3_multiview, orbit 36 views | 02 + 14 | 57.9 | 37.8 | 30.5 | partial (2 of 10). |
| 2026-10-12 | sam3_multiview, orbit 36 views | 14 only | 68.0 | 43.6 | 43.6 | not comparable yet (1 building). Column 0 IoU: experts label wall buttresses as column. 24% of points left undetermined count as errors. |

Full 10-building run completed 2026-10-15.
