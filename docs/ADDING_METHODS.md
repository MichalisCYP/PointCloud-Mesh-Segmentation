# Methods: layout and adding new ones

The repo is split by data type. A method lives under the modality it works on:

```
mesh/methods/<method>/          README.md, segment.py (+ .bat/.sh), results/
pointcloud/methods/<method>/    README.md, segment.py (+ .bat/.sh), data/, results/
```

A method that handles both (like `sam3_multiview`) keeps its implementation **once** in
`segkit/methods/<method>.py`, with a thin `segment.py` in each modality folder calling it.
Outputs are routed by the input's type, so mesh runs always land in `mesh/`, scans in `pointcloud/`.

| Method | Modalities | Type | Status |
|---|---|---|---|
| `sam3_multiview` | mesh, pointcloud | Zero-shot: SAM 3 text prompts on rendered views, voted onto 3D | Working |
| `ptv3_sonata` | pointcloud | Supervised: Point Transformer V3 + Sonata (Pointcept) | Set up, not run |

## Result format

Each run writes `<modality>/methods/<method>/results/<run>/` with at least:

| File | Content |
|---|---|
| `labels.npy` | int64, one label per input point (meshes: per sampled point); `-1` = undetermined |
| `points_labelled.ply` | points with class colours and a `label` property |
| `classes.json` | label id → class name |
| `run.json` | method, modality, input path, class list, options |
| `preview.jpg`, `legend.png` | quick look |
| `mesh_labelled.ply`, `mesh_labelled.glb` | meshes only: per-face labels / one object per class |

End the method with
`segkit.outputs.write_result(segkit.results_dir("<method>", "<modality>") / run, xyz, labels, class_names, mesh=..., face_index=..., run_info=...)`.

## Adding a method

1. Create `<modality>/methods/<name>/` with `README.md` and `segment.py`. Make `segment.py`
   accept `<input> --classes <name> --out <folder>`; then `tools/run_dataset.py` can run it on a benchmark.
2. Read inputs with `segkit.io` (`is_point_cloud`, `read_point_cloud`, `load_mesh`, `sample_mesh`)
   and classes with `segkit.classes.load_classes(name)`.
3. Write results with `segkit.outputs.write_result`.
4. Extra dependencies: a setup script in `envs/<name>/`.
5. Score with `tools/run_dataset.py` / `tools/evaluate.py`; log the run in `docs/EXPERIMENTS.md`.
