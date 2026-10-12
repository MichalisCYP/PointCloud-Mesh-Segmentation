# Dataset: ANNFASS

30 Cypriot heritage buildings (photogrammetry / TLS meshes, FBX) with expert part labels,
from the ANNFASS project (Artopoulos et al. 2023, *J. Cultural Heritage* 63; Deligiorgi et al. 2021).

## Raw data

`data/raw/annfass/<style folder>/<NN_Building>/*.fbx` (from the project's Google Drive; zips kept in
`data/archives/`). Several versions per building (`_F`, `_01`, `_B`, ...). Labels are **object names**:
`Column__Venetian_.003` = class `Column`, style `Venetian`. Spreadsheets with splits and the label
list are in the same folder.

## Files here

| File | Content |
|---|---|
| `split.json` | the paper's split ("August" sheet): 20 train / 10 test buildings |
| `label_map.json` | object-name label → paper's 16 classes (`classes/annfass.json`); rest → undetermined |
| `prepare.py` | builds evaluation ground truth (runs Blender) |
| `blender_export.py` | Blender side of `prepare.py` |

Label mapping decisions (the paper does not spell these out): door frame/way → door;
window frame/ornament/fanlight/bay → window; window shutters → shutters; tower minaret/bell → tower;
flying buttress → buttress; pilaster → column; pilaster ornament → ornament;
chimney, dormer, ground, ceiling, balcony, keystone → undetermined (ignored in evaluation).

## Prepare, run, evaluate

Whole test split in one go (runs the method on each building, then scores):

```bat
.venv\Scripts\python.exe tools\run_dataset.py --method sam3_multiview --dataset annfass --classes annfass -- --save-views
```

Step by step:

```bat
.venv\Scripts\python.exe mesh\datasets\annfass\prepare.py                 :: 10 test buildings (--split all for 30)
:: -> data\ground_truth\annfass\<id>\<id>.glb, <id>_gt.ply, meta.json

mesh\methods\sam3_multiview\segment.bat data\ground_truth\annfass\14_Stavros_tou_Misericou\14_Stavros_tou_Misericou.glb --classes annfass
.venv\Scripts\python.exe tools\evaluate.py --classes annfass --pairs ^
    mesh\methods\sam3_multiview\results\14_Stavros_tou_Misericou_annfass\mesh_labelled.ply ^
    data\ground_truth\annfass\14_Stavros_tou_Misericou\14_Stavros_tou_Misericou_gt.ply
```

Notes: only binary FBX versions are used (Blender cannot read ASCII FBX; every building has a
binary labelled version). Blender 5.1 crashes on building 25; `prepare.py` falls back to 4.2.
Labels are matched to faces by triangle centroid, so `<id>_gt.ply` has exactly the faces methods
get from `segkit.io.load_mesh(<id>.glb)`.
