# Methods

Each segmentation approach lives in its own folder here, with its own README and setup.
All methods share `segkit/` (I/O, rendering, colours, outputs, metrics) and write the
**same result folder**, so the tools in `tools/` (evaluation, renders) work on any of them.

| Method | Type | Status |
|---|---|---|
| [`sam3_multiview/`](sam3_multiview/) | Zero-shot: SAM 3 text prompts on rendered views, voted onto 3D | Working; runs on point clouds and meshes |
| [`ptv3_sonata/`](ptv3_sonata/) | Supervised: Point Transformer V3 fine-tuned from Sonata weights (Pointcept) | Set up, not run yet (needs labelled data) |

## Result contract

A method run writes `results/<method>/<run>/` containing at least:

| File | Content |
|---|---|
| `labels.npy` | int64, one label per input point (meshes: per sampled point); `-1` = undetermined |
| `points_labelled.ply` | points with class colours and a `label` property |
| `classes.json` | label id → class name |
| `run.json` | method name, input path, class list, options |
| `preview.jpg`, `legend.png` | quick look |
| `mesh_labelled.ply`, `mesh_labelled.glb` | meshes only: per-face labels / one object per class |

The easy way to satisfy it is to end the method with
`segkit.outputs.write_result(out_dir, xyz, labels, class_names, mesh=..., face_index=..., run_info=...)`.

## Adding a method

1. `methods/<name>/` with `segment.py` (or whatever entry point it needs), `README.md`, and `setup.*` if it needs extra dependencies.
2. Read inputs with `segkit.io` (`is_point_cloud`, `read_point_cloud`, `load_mesh`, `sample_mesh`) and classes with `segkit.classes.load_classes(name)`.
3. Write outputs with `segkit.outputs.write_result` into `results/<name>/<run>/`.
4. Compare with `tools/evaluate.py` and log the run in `docs/EXPERIMENTS.md`.
