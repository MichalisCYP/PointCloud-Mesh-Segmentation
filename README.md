# Heritage Point Cloud & Mesh Segmentation

Testbed for segmenting heritage buildings (point clouds and meshes) into architectural
elements, with several methods compared under one evaluation.

## Layout

```
methods/                       one self-contained folder per approach
  sam3_multiview/              zero-shot: SAM 3 text prompts on rendered views   [working]
    README.md                  how it works, options, limitations
    install.bat  setup.sh      environment
    segment.bat  segment.sh    run it on a file or folder
    segment.py                 the method
    results/<input>_<classes>/ its runs (git-ignored)
  ptv3_sonata/                 supervised: Point Transformer V3 + Sonata          [set up, not run]
    README.md  setup.sh  configs/  *.py
    data/                      its prepared training data (git-ignored)
    results/                   its predictions (git-ignored)
  README.md                    how to add a method; the result format all methods share

segkit/      shared library used by all methods: file I/O (PLY/LAS/LAZ/E57/TXT, OBJ/GLB/FBX),
             rendering, colours/legends, result writing, metrics
tools/       work on any method's results: evaluate.py, render_result.py, points_to_mesh.py
classes/     class lists shared by all methods: arch.json (10), annfass.json (ANNFASS paper, 16)
data/        inputs (git-ignored): raw/ scans and meshes, ground_truth/ expert labels
docs/        RESEARCH.md (survey), EXPERIMENTS.md (log of runs), papers/ (local PDFs, git-ignored)
external/    third-party checkouts installed by method setups: sam3/, Pointcept/ (git-ignored)
.venv/       Python environment shared by segkit, tools and sam3_multiview
```

## Quick start: sam3_multiview (Windows)

1. Request access to SAM 3 at <https://huggingface.co/facebook/sam3>.
2. `methods\sam3_multiview\install.bat`, then `.venv\Scripts\hf.exe auth login`.
3. Segment:
   ```bat
   methods\sam3_multiview\segment.bat data\raw\StavrosMisirikou.fbx --classes annfass
   methods\sam3_multiview\segment.bat data\raw\AgiosSavvas.e57 --classes annfass --zoom 1.8
   ```
4. Results: `methods\sam3_multiview\results\<name>_<classes>\`: `preview.jpg`, `points_labelled.ply` (CloudCompare), `mesh_labelled.glb` (Blender, one object per class).

## Tools (any method)

```bat
.venv\Scripts\python.exe tools\render_result.py methods\sam3_multiview\results\AgiosSavvas_annfass --size 2400
.venv\Scripts\python.exe tools\evaluate.py --classes annfass --pairs <pred mesh_labelled.ply> <gt.ply> ...
```
