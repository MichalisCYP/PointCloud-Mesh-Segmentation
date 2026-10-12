# Heritage Point Cloud & Mesh Segmentation

Testbed for segmenting heritage buildings into architectural elements, with methods compared
under one evaluation, split by data type.

## Layout

```
mesh/                              everything for meshes
  datasets/annfass/                ANNFASS benchmark: paper split, label map, ground-truth builder
  methods/sam3_multiview/          run scripts + results/ (ANNFASS buildings, other meshes)
pointcloud/                        everything for point clouds
  datasets/                        point-cloud benchmarks (none yet, e.g. ArCH)
  methods/sam3_multiview/          run scripts + results/ (Agios Savvas, other scans)
  methods/ptv3_sonata/             Point Transformer V3 + Sonata (supervised; set up, not run)

segkit/          shared library: file I/O, rendering, colours, result writing, metrics,
                 and method implementations used by both modalities (segkit/methods/)
tools/           work on any results: run_dataset.py, evaluate.py, render_result.py, points_to_mesh.py
envs/            environment setup: sam3/ (main .venv), pointcept/ (PTv3)
classes/         class lists: arch.json (10), annfass.json (ANNFASS paper, 16)
data/            inputs (git-ignored): raw/, ground_truth/, archives/
docs/            RESEARCH.md, EXPERIMENTS.md, ADDING_METHODS.md, papers/ (local)
external/        third-party checkouts: sam3/, Pointcept/ (git-ignored)
```

## Quick start (Windows)

1. Request access to SAM 3 at <https://huggingface.co/facebook/sam3>.
2. `envs\sam3\install.bat`, then `.venv\Scripts\hf.exe auth login`.
3. Segment:
   ```bat
   mesh\methods\sam3_multiview\segment.bat data\raw\StavrosMisirikou.fbx --classes annfass
   pointcloud\methods\sam3_multiview\segment.bat data\raw\AgiosSavvas.e57 --classes annfass --zoom 1.8
   ```
   Results land in `<mesh|pointcloud>\methods\sam3_multiview\results\<name>_<classes>\`
   (`preview.jpg`, `points_labelled.ply`, and for meshes `mesh_labelled.glb`).

## Benchmark (ANNFASS, meshes)

```bat
.venv\Scripts\python.exe mesh\datasets\annfass\prepare.py
.venv\Scripts\python.exe tools\run_dataset.py --method sam3_multiview --dataset annfass --classes annfass -- --save-views
```
Scores print next to the paper's (Artopoulos et al. 2023) and are saved to
`mesh\methods\sam3_multiview\results\eval_annfass_annfass.json`. Details: `mesh/datasets/annfass/README.md`.

Adding a method: `docs/ADDING_METHODS.md`. Run log: `docs/EXPERIMENTS.md`.
