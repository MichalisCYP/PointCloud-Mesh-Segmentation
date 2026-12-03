# Heritage Point Cloud & Mesh Segmentation

Testbed for segmenting heritage buildings into architectural elements, with methods compared
under one evaluation, split by data type.

## Layout

```
mesh/                              everything for meshes
  datasets/annfass/                ANNFASS benchmark: paper split, label map, ground-truth builder
  methods/sam3_multiview/          run scripts + results/ (ANNFASS buildings, other meshes)
pointcloud/                        everything for point clouds
  datasets/arch/                    ArCH benchmark: official split, 5-fold CV folds, ground-truth builder
  datasets/paphos_bim/              our Paphos 56-7 scan labelled from its two houses' IFC models (inside + outside)
  methods/<method>/                sam3_multiview, dinov3_probe, utonia_probe, fusion_probe, utonia_finetune;
                                   results/ also holds our own scans (Agios Savvas, Paphos 56-7)
  methods/ptv3_sonata/             Point Transformer V3 + Sonata via Pointcept (configs only, not run)

segkit/          shared library: file I/O, dataset splits/folds, rendering, colours, result writing, metrics,
                 and method implementations used by both modalities (segkit/methods/);
                 segkit/infer.py segments any file with the fine-tuned models
service/         web service + API (FastAPI, job queue, web page with 3D viewer)
tests/           pytest: outputs, API, and (-m gpu) the real models
tools/           run_dataset.py, evaluate.py, compare_figure.py, build_notebooks.py, render_result.py,
                 apply_finetuned.py (fine-tuned model on any scan), own_scan_figure.py (qualitative figure
                 for our own scans), map_predictions.py + score_regions.py + bim_figure.py (scoring against BIM
                 ground truth), points_to_mesh.py, overnight_finetune.ps1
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
   mesh\methods\sam3_multiview\segment.bat data\raw\meshes\StavrosMisirikou.fbx --classes annfass
   pointcloud\methods\sam3_multiview\segment.bat data\raw\scans\AgiosSavvas.e57 --classes annfass --zoom 1.8
   ```
   Or the Utonia model fine-tuned on ArCH (after `tools\overnight_finetune.ps1` has trained it):
   ```bat
   .venv-utonia\Scripts\python.exe tools\apply_finetuned.py data\raw\scans\51_030413_3235_Paphos_56_7_local_1Cm_merged.e57
   ```
   Results land in `<mesh|pointcloud>\methods\sam3_multiview\results\<name>_<classes>\`
   (`preview.jpg`, `points_labelled.ply`, and for meshes `mesh_labelled.glb`).

## Web service (CyI internal)

`tools\serve.bat` starts a web page and API on this workstation: upload a point cloud or mesh, get it back
segmented (LAZ / GLB) with a 3D viewer. Details: `service/README.md`. Headless/loopback-behind-tunnel mode:
`tools\serve-service.ps1` + `service\tasks\install-scheduled-task.ps1`, with `tools\tunnel.ps1` for the SSH
reverse tunnel.

## Benchmark (ANNFASS, meshes)

```bat
.venv\Scripts\python.exe mesh\datasets\annfass\prepare.py
.venv\Scripts\python.exe tools\run_dataset.py --method sam3_multiview --dataset annfass --classes annfass -- --save-views
```
Scores print next to the paper's (Artopoulos et al. 2023) and are saved to
`mesh\methods\sam3_multiview\results\eval_annfass_annfass.json`. Details: `mesh/datasets/annfass/README.md`.

Adding a method: `docs/ADDING_METHODS.md`. Run log: `docs/EXPERIMENTS.md`.
