# Paphos 56-7 with BIM ground truth

Our own scan of two houses in Paphos (`data/raw/scans/51_030413_3235_Paphos_56_7_local_1Cm_merged.e57`,
84.9 M points, interiors included) labelled from the two houses' IFC models
(`data/raw/ifc/51_030413_3235_Paphos_55.ifc`, `data/raw/ifc/51_030413_1304_Paphos_59.ifc`).

```bat
.venv\Scripts\python.exe pointcloud\datasets\paphos_bim\prepare.py      :: align, cut per house, label (about 15 min)
:: score a method that ran on the whole scan:
.venv\Scripts\python.exe tools\map_predictions.py --dataset paphos_bim --method utonia_finetune --run 51_030413_3235_Paphos_56_7_local_1Cm_merged_arch
.venv\Scripts\python.exe tools\evaluate.py --dataset paphos_bim --classes bim --method utonia_finetune --split test
```

- **Alignment:** the IFCs share one frame but not the scan's. `prepare.py` finds the rotation and shift from the roofs,
  refines with ICP and records the 4x4 transform and the fit per model in `data/ground_truth/paphos_bim/alignment.json`
  (plan-view check: `alignment.png`).
- **Cut:** each house is the scan inside that model's footprint plus 1.5 m; the garden is left out.
- **Labels** (`classes/bim.json`: wall, floor, ceiling, roof, door_window, stairs, column, beam, railing, other): the
  class of the nearest model surface within 5 cm. Points further away (furniture, clutter, anything not modelled, or
  where the model differs from the building) are undetermined and not scored. Rules are in `prepare.py`'s docstring.
- **Other class lists** are mapped onto `bim` by `mapping.json` (e.g. ArCH vault -> ceiling, ANNFASS shutters -> door_window).
- **Caveat:** BIM is a model, not a survey. Where it was drawn as designed rather than as built, or simplified, its
  "ground truth" is wrong; the fit numbers in `alignment.json` show how closely each model matches the scan.
