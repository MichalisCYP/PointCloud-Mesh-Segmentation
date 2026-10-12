# Heritage Point Cloud & Mesh Segmentation

Testbed for segmenting heritage buildings (point clouds and meshes) into architectural
elements, with several methods compared under one evaluation.

## Layout

```
segkit/            shared library: I/O (PLY/LAS/LAZ/E57/TXT, OBJ/GLB/FBX), rendering, colours, outputs, metrics
methods/           one folder per segmentation approach (see methods/README.md)
  sam3_multiview/    zero-shot: SAM 3 text prompts on rendered views, voted onto 3D   [working]
  ptv3_sonata/       supervised: Point Transformer V3 + Sonata (Pointcept)            [set up, not run]
tools/             method-independent: evaluate.py, render_result.py, points_to_mesh.py
classes/           class lists: arch.json (ArCH, 10), annfass.json (ANNFASS paper, 16)
data/              your inputs (git-ignored)
results/<method>/<run>/   outputs, same format for every method (git-ignored)
docs/              RESEARCH.md (survey), EXPERIMENTS.md (run log)
install.bat / segment.bat   Windows entry points (install.sh / segment.sh on Linux)
```

## Quick start (Windows)

1. Request access to SAM 3 at <https://huggingface.co/facebook/sam3>.
2. `install.bat`, then `.venv\Scripts\hf.exe auth login`.
3. Segment:
   ```bat
   segment.bat F:\data\building.fbx --classes annfass
   segment.bat F:\data\scan.e57 --classes annfass --zoom 1.8
   segment.bat F:\data\folder\
   ```
4. Open `results\sam3_multiview\<name>_<classes>\`: `preview.jpg`, `points_labelled.ply` (CloudCompare), `mesh_labelled.glb` (Blender, one object per class).

## Tools

```bat
:: high-resolution renders of any result
.venv\Scripts\python.exe tools\render_result.py results\sam3_multiview\AgiosSavvas_annfass --size 2400

:: score against expert labels (ANNFASS paper metrics)
.venv\Scripts\python.exe tools\evaluate.py --classes annfass --pairs <pred mesh_labelled.ply> <gt.ply> ...
```

Adding a method: see [methods/README.md](methods/README.md).
