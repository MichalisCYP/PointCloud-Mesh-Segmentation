# SAM 3 multi-view: meshes

How the method works, all options and limitations: [`segkit/methods/sam3_multiview.md`](../../../segkit/methods/sam3_multiview.md).

```bat
mesh\methods\sam3_multiview\segment.bat data\raw\building.fbx --classes annfass
.venv\Scripts\python.exe tools\run_dataset.py --method sam3_multiview --dataset annfass --classes annfass -- --save-views
```

Mesh specifics: the surface is sampled into `--mesh-points` (default 4 M) points with texture colour;
labels are voted back onto faces (`mesh_labelled.ply`, `mesh_labelled.glb`). Photogrammetry exports
that are Y-up need `--up y` (FBX is converted Z-up by Blender, so it does not).

`results/<input>_<classes>/` holds each run; `results/eval_<dataset>_<classes>.json` the benchmark scores.
