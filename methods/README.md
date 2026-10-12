# Methods

Each segmentation approach is a self-contained folder: its code, setup, README, any
method-specific data, and its own `results/`. All methods share `segkit/` (I/O, rendering,
colours, result writing, metrics) and `classes/`, and write the **same result format**, so
`tools/` (evaluation, renders) works on any of them.

| Method | Type | Status |
|---|---|---|
| [`sam3_multiview/`](sam3_multiview/) | Zero-shot: SAM 3 text prompts on rendered views, voted onto 3D | Working; point clouds and meshes |
| [`ptv3_sonata/`](ptv3_sonata/) | Supervised: Point Transformer V3 fine-tuned from Sonata weights (Pointcept) | Set up, not run yet (needs labelled data) |

## Folder template

```
methods/<name>/
  README.md        what it is, how to install and run, known limitations
  install.bat / setup.sh   extra dependencies, if any
  segment.bat / segment.sh entry point(s)
  segment.py       the method (or whatever it needs)
  data/            method-prepared inputs, if any (git-ignored)
  results/<run>/   outputs (git-ignored)
```

## Result format

Each run writes `methods/<name>/results/<run>/` with at least:

| File | Content |
|---|---|
| `labels.npy` | int64, one label per input point (meshes: per sampled point); `-1` = undetermined |
| `points_labelled.ply` | points with class colours and a `label` property |
| `classes.json` | label id → class name |
| `run.json` | method name, input path, class list, options |
| `preview.jpg`, `legend.png` | quick look |
| `mesh_labelled.ply`, `mesh_labelled.glb` | meshes only: per-face labels / one object per class |

The easy way to produce it: end the method with
`segkit.outputs.write_result(segkit.results_dir("<name>") / run, xyz, labels, class_names, mesh=..., face_index=..., run_info=...)`.

## Adding a method

1. Copy the folder template above.
2. Read inputs with `segkit.io` (`is_point_cloud`, `read_point_cloud`, `load_mesh`, `sample_mesh`) and classes with `segkit.classes.load_classes(name)`.
3. Write results with `segkit.outputs.write_result` into `segkit.results_dir("<name>")`.
4. Score with `tools/evaluate.py` and log the run in `docs/EXPERIMENTS.md`.
