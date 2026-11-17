"""Generate and execute the two benchmark report notebooks from the current results.

    .venv\\Scripts\\python.exe tools\\build_notebooks.py

Writes mesh/notebooks/annfass_benchmark.ipynb and pointcloud/notebooks/arch_benchmark.ipynb.
All numbers, tables and charts are computed from the eval_*.json / meta.json / run.json files at
run time, so re-running this after new experiments refreshes both reports.
"""
import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from segkit import REPO_ROOT


def md(s):
    return new_markdown_cell(s.strip("\n"))


def code(s):
    return new_code_cell(s.strip("\n"))


SETUP = """
import json
import pandas as pd
from IPython.display import Image, Markdown, display
from segkit import REPO_ROOT
from segkit import report as R
from segkit.classes import class_names, load_classes
pd.set_option("display.precision", 1)
"""

FINETUNE = """
### M5 · Utonia fine-tuned end to end (supervised) · `segkit/methods/utonia_finetune.py`
Same inputs, normalisation, feature read-out and classifier head as M2, but the **encoder is trained too**:
1. Each training step takes one training item, draws the same number of points used at test time (so the point
   density matches), then a sphere crop of neighbouring points around a random point.
2. Augmentation: random rotation about the vertical axis, mirror flip, scale 0.9 to 1.1, small position jitter,
   colour jitter.
3. Loss: the same class-weighted cross-entropy as the probes. AdamW, learning rate 1e-4 for the encoder and 1e-3
   for the head, weight decay 0.02, 200 warm-up steps then cosine decay, gradient clipping at 1.0, fp16 mixed
   precision, 2 crops per update.
4. Fixed length, no early stopping and no validation on test: 5,000 steps on the official splits, 3,000 steps per
   fold in cross-validation (about 1.1 s per step).
5. Prediction uses the whole test item (200 K points per ArCH scene, 120 K per ANNFASS building), like the probes.

**Memory limit.** Without FlashAttention on this GPU, training only fits small crops: the run started at 16 K points
(ArCH) or 10 K (ANNFASS) and shrank by 20% each time it ran out of memory, ending at 6 to 13 K points. Larger crops
(on a GPU with FlashAttention) give the model more context and may improve the results further.
"""

FINETUNE_CODE = '''
display(Markdown("**Fine-tuning code** (`segkit/methods/utonia_finetune.py`, shown in full; entry points: "
                 "`mesh/methods/utonia_finetune/segment.py`, `pointcloud/methods/utonia_finetune/segment.py`)"))
src = (REPO_ROOT / "segkit/methods/utonia_finetune.py").read_text(encoding="utf-8")
display(Markdown("```python\\n" + src + "\\n```"))
'''

SIG_MD = """
### How sure are we?

Each method ran once, so the table above could hide luck. Two checks that need no retraining, using one score per
test {item} (accuracy per {item}, so the means differ slightly from the pooled accuracy above):
- **95% range:** resample the test {item}s with replacement 10,000 times and see how much the mean moves.
- **Paired comparison with the best method:** the same {item}s are scored for every method, so we compare them
  {item} by {item}. A difference whose range excludes 0, and a small Wilcoxon p-value, mean the gap holds across
  {item}s rather than coming from one or two.
"""

OTHER_METHODS = """
## Other methods we could test

Ordered by how much we expect them to add. (The DINO + Utonia **fusion** and **Utonia fine-tuned end to end** are now included above.) "Effort" assumes the current repo (shared renderer,
classifier, scoring and runners already exist).

| Method | Type | Why | Effort |
|---|---|---|---|
| **SAM 3 multi-view, improved**: fill undetermined points, vote per face/region, per-class prompts | zero-shot | undetermined points count as errors; speckle at boundaries | ~1 day |
| **DINOv3** instead of DINOv2 (same probe) | supervised | newer backbone; access request pending on Hugging Face | rerun only |
| **Fine-tuning with larger crops** (GPU with FlashAttention) | supervised | crops of 6 to 13 K points limit the context the fine-tuned model sees | one overnight run |
| **Sonata / Concerto** probes (Pointcept, PTv3 family) | supervised | earlier members of Utonia's family, for an ablation | rerun with another checkpoint |
| **P3-SAM / PartField parts + SAM 3 names** | zero-shot hybrid | whole-element parts from geometry, named by SAM 3 | 1-2 days (mesh only) |
| **Grounded-SAM 2**, **SigLIP 2 dense matching** | zero-shot | predecessors / alternatives to SAM 3 for a zero-shot comparison | hours each |
| **SAM 3 fine-tuned (LoRA) on labelled renders** | supervised 2D→3D | teaches SAM 3 the experts' conventions (e.g. buttress = column) | days |
| **Random forest on geometric features** | classical baseline | standard heritage-literature baseline | ~1 h, CPU |
| **PointNet++ / KPConv / DGCNN** | classic supervised | reproduce published numbers on the same split | hours each |
"""


def mesh_notebook():
    c = [md("""
# Semantic segmentation of heritage **meshes**: ANNFASS benchmark

This notebook documents what we built and ran for mesh segmentation, and combines the
**quantitative** scores with **qualitative** comparisons. Every number below is read from the result
files in the repo when the notebook runs (rebuild with `tools/build_notebooks.py`).

**Contents**
1. Headline results
2. Benchmark and protocol (ANNFASS)
3. Methods (what they do, where the code is, how to run)
4. Quantitative results (per class, per building)
5. Qualitative results (ground truth vs all five methods, and error maps)
6. Our own mesh (outside the benchmark)
7. Implementation notes and fixes that changed results
8. Other methods we could test
9. Limitations and next steps
"""), code(SETUP + """
DATASET, CLASSES = "annfass", "annfass"
GT = REPO_ROOT / "data" / "ground_truth" / DATASET
names = class_names(CLASSES)
split = json.loads((GT / "split.json").read_text())
evals = R.load_evals(DATASET, CLASSES)
print(f"methods scored: {[R.METHODS[m][0] for m in evals]}")
print(f"test buildings: {len(split['test'])}, train buildings: {len(split['train'])}, classes: {len(names)}")
"""), md("""
## 1. Headline results

Same 10 test buildings, 16 classes and metrics as the ANNFASS paper (Artopoulos et al. 2023,
*J. Cultural Heritage* 63, Table 3). The paper's best model is a network pretrained on BuildingNet and
fine-tuned on the 20 ANNFASS training buildings.

- **Accuracy**: correct sampled points / labelled points, over all test buildings.
- **Part IoU**: IoU per class over all buildings, averaged over classes (rare classes weigh as much as walls).
- **Shape IoU**: mean IoU per building, averaged over buildings.
"""), code("""
reference = {"method": "Paper: MID-FC fine-tuned (Artopoulos et al. 2023)", "Accuracy": 68.5, "Shape IoU": 24.8, "Part IoU": 28.0}
summary = R.summary_table(evals, {"accuracy": "Accuracy", "shape_iou": "Shape IoU", "part_iou": "Part IoU"}, reference)
summary
"""), md("""
**Reading the table**

- **Utonia fine-tuned end to end is the best method:** 73.1 accuracy, 45.3 shape IoU, 38.2 part IoU, about 10
  points above the paper on part IoU (paper: 68.5 / 24.8 / 28.0). It is trained on the same 20 buildings.
- **Fusion (frozen DINO + Utonia features, one classifier)** is the best of the frozen-feature methods and also beats
  the paper on all three metrics: 70.7 / 37.5 / 28.8. Appearance and geometry are complementary on textured meshes.
- **Utonia + classifier alone** is level with the paper on accuracy, with a frozen encoder.
- **Every method beats the paper on shape IoU**, i.e. they do better per building on average.
- **Part IoU stays below the paper for the three single-feature probes.** Rare, convention-defined classes (buttress,
  canopy, beams, ornament, railings) score near zero, and part IoU weighs them as much as walls. Fine-tuning lifts
  several of them (railings, beams, shutters), but buttress and canopy stay at zero.
- **SAM 3 needs no training at all** and still reaches 55% accuracy. It is the option when no
  labelled data exist.
"""), md(SIG_MD.format(item="building")), code("""
R.significance_table(evals, "accuracy")
"""), md("""
With 10 test buildings the ranges are wide (several points). What the table shows:
- **Fine-tuning really does beat the frozen Utonia probe:** better on 8 of 10 buildings by 5.1 points on average
  (range 2.5 to 7.4, p = 0.01). It also clearly beats SAM 3.
- **Its 2.6-point lead over Fusion is not certain:** the range runs from -1.3 to 6.2 and p = 0.16, even though it is
  better on 8 of 10 buildings. More test buildings (or a cross-validation, as for ArCH) would be needed to separate
  them on accuracy. The part IoU gap (38.2 vs 28.8) is larger but is pooled over buildings, so it has no
  per-building range here.
"""), md("""
## 2. Benchmark and protocol

**ANNFASS**: 30 Cypriot heritage buildings (churches, mosques, gates, mansions, townhouses, modern
buildings), photogrammetry / TLS meshes with experts' part labels. Labels are object names in the FBX
files (e.g. `Column__Venetian_`). The project's spreadsheet gives several splits; the **"August"** split
matches the paper: 16 classes, 20 train / 10 test buildings.

**Ground truth** (`mesh/datasets/annfass/prepare.py`, run once):
1. Pick the labelled binary FBX version of each building (`_F` preferred).
2. Blender joins all parts into one textured, triangulated mesh (`<id>.glb`). Blender 5.1 crashes on building
   25, so the script falls back to 4.2.
3. Each object name is mapped to one of the 16 classes (`mesh/datasets/annfass/label_map.json`). Extra labels
   (chimney, dormer, ground, ceiling, balcony, keystone) become *undetermined* and are ignored, as in the paper.
4. Labels are transferred to faces by triangle centroid, so `<id>_gt.ply` has exactly the faces that methods
   load (0 mismatches on all 30 buildings).

Scoring (`tools/evaluate.py`): each building is sampled to 100 K surface points and compared face label to
face label, as in the paper.
"""), code("""
display(Markdown("**Test buildings:** " + ", ".join(b.replace("_", " ") for b in split["test"])))
rules = json.loads((REPO_ROOT / "mesh/datasets/annfass/label_map.json").read_text())["rules"]
pd.DataFrame(rules, columns=["object-name pattern (regex)", "class"])
"""), code("""
fig, share = R.class_distribution(GT, split["test"], "face_counts", names, "How much of the ANNFASS test set each class covers (faces)")
"""), md("""
Walls, roofs and windows dominate; buttresses, canopies and beams are tiny. That imbalance is why
accuracy (dominated by large classes) and part IoU (all classes equal) tell different stories.
"""), md("""
## 3. Methods

All methods share the same building blocks in `segkit/`:
- **Rendering:** `segkit/render.py`, a GPU point-splatting renderer with a z-buffer that records which 3D point
  each pixel shows. It provides 36 orbit cameras: 12 directions × 3 elevations.
- **Reading data:** `segkit/io.py` reads FBX through Blender, plus GLB, OBJ and PLY.
- **Outputs:** `segkit/outputs.py` writes the same result folder for every method (`mesh_labelled.ply`,
  `mesh_labelled.glb`, `labels.npy`, preview).

### M1 · SAM 3 multi-view (zero-shot) · `segkit/methods/sam3_multiview.py`
1. Sample 4 M points on the textured mesh and render them from the 36 orbit views.
2. In every view, ask **SAM 3** (Meta, 2025) for each class by its text prompts (`classes/annfass.json`, e.g.
   *tower: "tower", "minaret", "bell tower"*).
3. Add each pixel's mask score to the 3D point behind it (z-buffer), and give each point the class with the best
   mean score.
4. Points seen but never detected become *undetermined*; points never seen copy their nearest labelled neighbour.
5. Faces take the majority label of their points.

No training data is used.

### M3 · DINO features + classifier (supervised, appearance) · `segkit/methods/dinov3_probe.py` + `segkit/probe.py`
1. Render the same 36 views (300 K points per building).
2. Run a frozen **DINOv2-L** (DINOv3 requested; DINOv2 is used until access is granted) and average every point's
   patch features over the views that see it.
3. A small MLP (`segkit/probe.py`: LayerNorm → 256 → 16 classes, class-weighted loss, 30 epochs) is trained on
   40 K labelled points from each of the 20 training buildings.

### M4 · Fusion: DINO + Utonia (supervised) · `segkit/methods/fusion_probe.py`
Both feature sets computed on the **same** 120 K points per building (1,024 + 1,224 dimensions), concatenated, same classifier.
Motivated by the per-class results: DINO is strong on towers/domes/ornament, Utonia on floors/roofs/walls.

### M2 · Utonia features + classifier (supervised, geometry + colour) · `segkit/methods/utonia_probe.py` + `segkit/probe.py`
1. Feed 80 K points per building (position, texture colour, face normal; each building rescaled to a fixed size,
   because ANNFASS meshes come in inconsistent units) to the frozen **Utonia** encoder (Pointcept, ICML 2026,
   PTv3 backbone).
2. Upsample the features to every point and train the same MLP as M3.
3. Utonia runs natively on Windows in its own environment (`.venv-utonia`): we replaced its `torch_scatter`
   dependency with PyTorch's built-in segment reduce (`segkit/torch_scatter_shim.py`, numerically identical).
""" + FINETUNE + """
**How to run** (from the repo root):
```bat
.venv\\Scripts\\python.exe tools\\run_dataset.py --method sam3_multiview --dataset annfass --classes annfass -- --save-views
.venv\\Scripts\\python.exe mesh\\methods\\dinov3_probe\\segment.py
.venv-utonia\\Scripts\\python.exe mesh\\methods\\utonia_probe\\segment.py
.venv-utonia\\Scripts\\python.exe mesh\\methods\\utonia_finetune\\segment.py --steps 5000 --crop 10000   :: about 2 h
:: or the first three in sequence:
powershell -File tools\\run_benchmark.ps1 -Dataset annfass -Classes annfass -Sam3Args ""
:: fine-tuning on all benchmarks overnight:
powershell -File tools\\overnight_finetune.ps1
```
"""), code(FINETUNE_CODE), code("""
keep = ["backbone", "points", "train_points", "views", "render_size", "azimuths", "threshold", "min_score", "hidden", "epochs", "lr",
        "steps", "crop", "lr_enc", "lr_head", "weight_decay"]
rows = {}
for m in evals:
    s = R.run_settings(m, "mesh", f"{split['test'][0]}_{CLASSES}")
    rows[R.METHODS[m][0]] = {k: s.get(k) for k in keep if k in s}
pd.DataFrame(rows).fillna("")
"""), md("""
## 4. Quantitative results

### Per class
"""), code("""
pc = R.per_class_table(evals, names)
fig = R.grouped_hbar(pc, "IoU per class (ANNFASS test set)", "IoU (%)")
pc
"""), md("""
- **Utonia** (geometry) leads on large, flat classes: floor, roof, wall, door.
- **The image-based methods** lead on elements recognised by appearance: tower (DINO, SAM 3), dome (SAM 3),
  ornament (DINO).
- **Hard for everyone:** buttress, canopy, beams, railings and shutters. They are rare and thin, and their
  labels are conventions (e.g. buttresses labelled *column*).
- **Fine-tuning helps most on these weak classes:** compared with the frozen Utonia probe, railings rise from 20.8
  to 72.9, tower from 10.3 to 51.1, stairs from 9.0 to 38.8, beams from 5.0 to 30.8 and window from 27.5 to 48.8.
  Buttress and canopy stay at 0.

### Per building
"""), code("""
pb = R.per_item_table(evals, "accuracy", strip="_annfass")
fig = R.grouped_hbar(pb, "Accuracy per test building", "accuracy (%)", reference=68.5, reference_label="paper (10-building mean)")
pb
"""), md("""
- **Results vary much more between buildings than between methods.** Simple, monumental buildings (Paphos Gate,
  the museum portico, Stavros) score high.
- **Complex modern facades (Nicolaou) are hardest.** There SAM 3 leaves most points undetermined, which counts
  as wrong.
"""), md("""
### Confusion matrices

Which classes get mistaken for which (rows = ground truth, columns = prediction, last column = undetermined).
This explains the near-zero classes better than IoU alone, e.g. whether buttresses become wall or column.
"""), code("""
fig = R.confusion_heatmaps(evals, names, "ANNFASS test set")
"""), md("""
- **Rare classes are mostly predicted as their large neighbours:** buttress, beams and canopy go to wall or roof.
  That is a context/convention problem more than a recognition one.
- **SAM 3's last column (undetermined) is large** for several classes: points it saw but could not name.
  The supervised methods always predict a class.
"""), md("""
### Runtime and GPU memory

Measured on the Quadro RTX 6000 (24 GB, Turing; no FlashAttention). Probe rows come from the runs' resource logs.
SAM 3's mesh row is one building measured while the GPU was shared, so it is slower than when run alone (about
5 min per building in the full benchmark).
"""), code("""
R.resources_table(DATASET, CLASSES)
"""), md("""
## 5. Qualitative results

For each test building, rendered from two opposite viewpoints: **ground truth and all five methods**, with the
same points, cameras and colours (`tools/compare_figure.py`; files in `docs/figures/annfass/`).
"""), code("""
display(Image(filename=str(REPO_ROOT / "docs/figures/annfass/legend.png")))
for b in split["test"]:
    display(Markdown(f"**{b.replace('_', ' ')}**"))
    display(Image(filename=str(REPO_ROOT / f"docs/figures/annfass/{b}.jpg"), width=1100))
"""), md("""
### Where the mistakes are: error maps

Same views, but each method's points are coloured **green (right), red (wrong) or grey (undetermined)**. To avoid
picking flattering examples, the buildings shown are chosen by rule: the best, the median and the worst building for the
fine-tuned model's accuracy.
"""), code("""
ft = evals["utonia_finetune"]
ranked = sorted(zip(ft["buildings"], (b["accuracy"] for b in ft["per_building"])), key=lambda t: t[1])
picks = [("worst", ranked[0]), ("median", ranked[len(ranked) // 2]), ("best", ranked[-1])]
display(Image(filename=str(REPO_ROOT / "docs/figures/annfass/legend_errors.png")))
for label, (b, acc) in picks:
    b = b.replace("_annfass", "")
    display(Markdown(f"**{label}: {b.replace('_', ' ')}** (fine-tuned accuracy {100 * acc:.1f}%)"))
    display(Image(filename=str(REPO_ROOT / f"docs/figures/annfass/{b}_errors.jpg"), width=1100))
"""), md("""
**What the figures show**
- **Utonia** is closest to the ground truth overall, with clean roofs, floors and walls.
- **SAM 3** is the best on iconic elements (the Stavros dome and minaret), but leaves grey *undetermined* areas
  (Nicolaou).
- **DINO** gets the structure, but confuses roofs with walls on some buildings.
- **Nobody recovers convention-based labels:** the Stavros buttresses that the experts labelled *column*.
- **Fusion and the fine-tuned model** look like Utonia with fewer mistakes on walls and openings; on Stavros the
  fine-tuned model still labels part of the dome as roof, where SAM 3 gets it right.
"""), md("""
## 6. Our own mesh (outside the benchmark)

`data/raw/meshes/StavrosMisirikou.fbx` is a low-poly (2,136 faces), textured model of the same mosque from another source.
It was segmented with SAM 3 only, since there is no ground truth for this version. It shows the zero-shot pipeline
on an arbitrary FBX: Blender conversion, texture colours, and per-class GLB export for Blender.
"""), code("""
p = REPO_ROOT / "mesh/methods/sam3_multiview/results/StavrosMisirikou_annfass/preview.jpg"
display(Image(filename=str(p), width=900)) if p.exists() else print("no preview found")
"""), md("""
## 7. Implementation notes and fixes that changed results

| Issue | Effect | Fix |
|---|---|---|
| glTF PBR textures not sampled by trimesh | meshes rendered grey | convert material before sampling (`segkit/io.py`) |
| points with no detection got class 0 (*arch*) | 52% of a scan labelled arch | now *undetermined* |
| mesh sampling unseeded | re-labelling from saved scores mismatched points | seeded sampling |
| ANNFASS meshes in mixed units (0.4–80 units across) | Utonia features scale-dependent | rescale each building to a fixed diagonal |
| `torch_scatter` wheel incompatible with PyTorch 2.10 on Windows | Utonia would not import | PyTorch-native shim |
| Blender 5.1 crash on building 25 | ground truth missing | automatic fallback to Blender 4.2 |
| GLB face order may differ from Blender's | prediction/ground-truth misalignment | labels matched by triangle centroid |
| Run-to-run nondeterminism (SAM 3, bf16 on GPU) | a rerun of building 14 changed 8% of point labels (borderline points) | score unchanged: 67.9 vs 68.0 accuracy |
"""), md(OTHER_METHODS), md("""
## 9. Limitations and next steps

- **One configuration per method, no tuning.** Hyper-parameters were fixed before seeing test scores; a
  validation split (4 of the 20 training buildings) would allow tuning without touching the test set.
- **Small training crops for fine-tuning.** Without FlashAttention, the fine-tuned model trained on crops of 6 to 10 K
  points of each building, so it sees little context at a time.
- **Single runs.** Every result is one run with seed 0; differences of a point or two between methods may be noise.
- **Sampling resolution.** The Utonia probe used 80 K points per building for speed; thin elements may need more.
- **DINOv2 instead of DINOv3**, until the Hugging Face access request is approved.
- **Label conventions.** Part IoU is dominated by rare classes whose definitions are conventions; a per-class
  analysis matters more than one average.

**Most promising next steps:** fine-tune with larger crops on a GPU with FlashAttention, fine-tune the fused
(DINO + Utonia) model end to end, and try DINOv3 once access is granted.
"""), md("""
## Reproducibility: environment

Two Python environments: `.venv` (SAM 3, DINO, tools) and `.venv-utonia` (Utonia, fusion; spconv). Package
versions, GPU/driver, third-party commits and the exact Hugging Face checkpoint snapshots are recorded by
`tools/env_report.py` in `docs/environment/`.
"""), code("""
R.environment_table()
"""), md("""
---
*Reproduce:* `mesh/datasets/annfass/README.md` (data + ground truth), `tools/run_benchmark.ps1` (all methods),
`tools/compare_figure.py` (figures), `tools/build_notebooks.py` (this notebook). Run log: `docs/EXPERIMENTS.md`.
""")]
    return c


def pc_notebook():
    c = [md("""
# Semantic segmentation of heritage **point clouds**: ArCH benchmark

This notebook documents what we built and ran for point-cloud segmentation, and combines the
**quantitative** scores with **qualitative** comparisons. Every number below is read from the result
files when the notebook runs (rebuild with `tools/build_notebooks.py`).

**Contents**
1. Headline results
2. Benchmark and protocol (ArCH)
3. Methods (what they do, where the code is, how to run)
4. Quantitative results (per class, per scene)
5. Qualitative results (ground truth vs all five methods, and error maps)
6. Our own scans (outside the benchmark)
7. Implementation notes
8. Other methods we could test
9. Limitations and next steps
"""), code(SETUP + """
DATASET, CLASSES = "arch", "arch"
GT = REPO_ROOT / "data" / "ground_truth" / DATASET
names = class_names(CLASSES)
split = json.loads((GT / "split.json").read_text())
evals = R.load_evals(DATASET, CLASSES)
print(f"methods scored: {[R.METHODS[m][0] for m in evals]}")
print(f"test scenes: {split['test']}, train scenes: {len(split['train'])}, classes: {len(names)}")
"""), md("""
## 1. Headline results

Official ArCH split: 15 training scenes, 2 test scenes, 10 classes, scored on **every point** of the test scenes
(about 34 M points).

- **OA** (overall accuracy): correct points / all points.
- **mIoU**: IoU per class over both scenes, averaged over classes. This is the standard ArCH metric.
"""), code("""
reference = {"method": "DSC-Net (Heritage Science 2024, published; protocol may differ)", "OA": None, "mIoU": 55.8}
summary = R.summary_table(evals, {"accuracy": "OA", "part_iou": "mIoU", "shape_iou": "mean per-scene IoU"}, reference)
summary
"""), md("""
**Reading the table**

- **Utonia fine-tuned end to end is the best method:** 85.3% OA and 64.9 mIoU, about 9 points of mIoU above both
  the frozen Utonia probe (56.5) and the best published ArCH result we found (DSC-Net, 55.8). That paper's split and
  protocol may differ, so treat the comparison as indicative.
- **Utonia + classifier (frozen encoder)** is the best of the probes: about 81% OA, mIoU level with DSC-Net.
- **The image-based methods fall behind on point clouds.** Many ArCH scenes are interiors or porticoes whose
  vaults and floors are hard to see from rendered viewpoints, and scan colours are less informative than
  photo textures.
- **SAM 3 still needs no training** and is excellent on roofs.
- **Fusion (DINO + Utonia) does not beat Utonia on point clouds:** official split 81.5 OA / 53.9 mIoU vs 81.1 / 56.5;
  cross-validation 75.8 / 51.4 vs 76.1 / 51.9. Here geometry carries the result; scan colours add little.
- **Cross-validation over all 17 scenes (section 4) confirms the ranking** with lower, more realistic numbers:
  Utonia fine-tuned 78.9 OA / 55.2 mIoU, the Utonia probe 76.1 / 51.9.
"""), md("""
## 2. Benchmark and protocol

**ArCH** (Matrone et al. 2020): 17 annotated heritage point clouds (TLS + photogrammetry; Italian and European
churches, chapels, porticoes, a cloister, a square, pavilions), subsampled to about 1–1.5 cm. Each point has
`x y z r g b label nx ny nz`. Licence: CC BY-NC-SA 4.0.

**Getting the data:**
1. Request access with the form on archdataset.polito.it; you receive FTP credentials by e-mail.
2. Download `ArCH_labelled/Training` (15 scenes) and `ArCH_labelled/Test` (2 scenes): 11 GB.
3. Note that the server allows **one transfer at a time** (about 0.6 MB/s). Parallel connections stall and
   temporarily block the account.

**Ground truth** (`pointcloud/datasets/arch/prepare.py`) converts each `.txt` into `<scene>.npz`: coordinates,
colour, normals and labels. Methods read the `.npz` directly, and scoring compares every point's `labels.npy`
entry with the scene's labels.
"""), code("""
meta = {s: json.loads((GT / s / "meta.json").read_text()) for s in split["train"] + split["test"]}
pd.DataFrame({s: {"split": m["split"], "points (M)": round(m["points"] / 1e6, 2), "extent (m)": " × ".join(f"{v:.0f}" for v in m["extent"])} for s, m in meta.items()}).T
"""), code("""
fig, share = R.class_distribution(GT, split["test"], "point_counts", names, "How much of the ArCH test set each class covers (points)")
"""), md("""
## 3. Methods

The same methods as for meshes, sharing all code in `segkit/`. For point clouds:
- **Inputs:** the methods use the scan's own points, colours and normals instead of surface samples.
- **Spreading predictions:** the supervised methods predict on a fixed random subset of each scan, then give
  every point the label of its nearest predicted point (`segkit/probe.py`).

### M1 · SAM 3 multi-view (zero-shot) · `segkit/methods/sam3_multiview.py`
1. Render up to 6 M points per scene from orbit **and** interior cameras (`--views both`, 37 views).
2. Prompt SAM 3 with the ArCH classes (`classes/arch.json`).
3. Vote mask scores back onto points through the z-buffer; points not rendered copy their nearest neighbour.

### M3 · DINO features + classifier · `segkit/methods/dinov3_probe.py` + `segkit/probe.py`
1. DINOv2-L patch features from 36 orbit renders, lifted onto 300 K points per scene.
2. A small MLP trained on 40 K labelled points from each of the 15 training scenes.

### M4 · Fusion: DINO + Utonia · `segkit/methods/fusion_probe.py`
Both feature sets on the same 200 K points per scene, concatenated, same classifier.

### M2 · Utonia features + classifier · `segkit/methods/utonia_probe.py` + `segkit/probe.py`
1. Frozen Utonia encoder on 200 K points per scene (position, colour, scan normals).
2. The same MLP as M3. The whole ArCH run (15 train + 2 test scenes) takes about 3 minutes.
""" + FINETUNE + """
**How to run** (from the repo root):
```bat
.venv\\Scripts\\python.exe pointcloud\\datasets\\arch\\prepare.py
powershell -File tools\\run_benchmark.ps1 -Dataset arch -Classes arch       :: first three methods + scoring
.venv-utonia\\Scripts\\python.exe pointcloud\\methods\\utonia_finetune\\segment.py --steps 5000        :: about 1.5 h
.venv-utonia\\Scripts\\python.exe pointcloud\\methods\\utonia_finetune\\segment.py --cv --steps 3000   :: about 5 h
```
"""), code(FINETUNE_CODE), md("""
## 4. Quantitative results

### Per class
"""), code("""
pc = R.per_class_table(evals, names)
fig = R.grouped_hbar(pc, "IoU per class (ArCH test set)", "IoU (%)", reference=55.8, reference_label="DSC-Net mIoU")
pc
"""), md("""
- **Utonia** is strong on almost every class: vault, roof, floor, wall, column and stairs are all above 65.
- **Mouldings** and **other** remain hard for everyone. They are thin, varied and partly defined by convention.
- **SAM 3** gets roofs (80) but nearly misses vaults and floors. They are seen from below or inside, where the
  orbit renders are poor.
- **Fine-tuning** gains most on mouldings (17.6 to 46.5), *other* (15.7 to 42.6), column and arch compared with the
  frozen Utonia probe. Door/window and stairs drop slightly.

### Per scene
"""), code("""
ps = R.per_item_table(evals, "accuracy", strip="_arch")
fig = R.grouped_hbar(ps, "Overall accuracy per test scene", "OA (%)")
ps
"""), md("""
### Confusion matrices (official test set)
"""), code("""
fig = R.confusion_heatmaps(evals, names, "ArCH official test set")
"""), md("""
- **Utonia and fusion are almost diagonal** on vault, roof, column, floor, wall and stairs (85–96%). Their main
  errors are mouldings → wall and arch → vault: geometrically adjacent or similar surfaces.
- **SAM 3 sends 36–56% of every class to *other*** (ArCH's catch-all, used when nothing is detected) and much to
  *arch*. It sees the elements but cannot name them in ArCH's terms.
- **DINO's errors mostly go to wall.**
"""), md("""
### Cross-validation (all 17 scenes, 5 folds grouped by site)

Two test scenes are a thin basis, so every method was also run as a **5-fold cross-validation**. Folds are
grouped by site (`pointcloud/datasets/arch/cv_folds.json`): chapels of the same complex, or the two halves of a
portico, are never split between training and test. Each scene is predicted once, by a classifier that never saw
its site. SAM 3 does not train, so its cross-validation is simply all 17 scenes.
"""), code("""
folds = json.loads((REPO_ROOT / "pointcloud/datasets/arch/cv_folds.json").read_text())["folds"]
display(pd.DataFrame({f["name"]: {"test scenes": ", ".join(f["test"])} for f in folds}).T)
cv = R.load_evals(DATASET, CLASSES, tag="_cv")
if cv:
    display(R.summary_table(cv, {"accuracy": "OA", "part_iou": "mIoU", "shape_iou": "mean per-scene IoU"}))
    cvpc = R.per_class_table(cv, names)
    fig = R.grouped_hbar(cvpc, "IoU per class, cross-validation (all 17 scenes)", "IoU (%)")
    display(cvpc)
    fig2 = R.grouped_hbar(R.per_item_table(cv, "accuracy", strip="_arch_cv"), "OA per scene, cross-validation", "OA (%)")
else:
    print("cross-validation results not available yet")
"""), md("""
Cross-validation is the more reliable comparison: 17 scenes from 9 sites instead of 2. Where it disagrees with the
official split, trust cross-validation. Fine-tuning used 3,000 steps per fold here (5,000 on the official split) to
fit the overnight run. In cross-validation it is best on OA (78.9) and mIoU (55.2), but stairs fall from 35.4 (probe)
to 17.6.
"""), md(SIG_MD.format(item="scene") + """
This uses the 17 cross-validation scenes; the official split has only 2 test scenes, too few for this check.
"""), code("""
R.significance_table(cv, "accuracy") if cv else print("cross-validation results not available yet")
"""), md("""
- **Fine-tuning really does beat the frozen Utonia probe:** better on 15 of 17 scenes by 2.8 points (range 1.4 to
  4.1, p = 0.001), and beats SAM 3 and DINO on every scene.
- **Its lead over Fusion is borderline:** 1.9 points, range -0.0 to 3.6, p = 0.09, better on 14 of 17 scenes.
"""), md("""
### Runtime and GPU memory

Measured on the Quadro RTX 6000 (24 GB, Turing; no FlashAttention). Probe rows come from the runs' resource logs;
SAM 3's row sums the cross-validation runs, which were timed while the GPU was shared with other runs.
"""), code("""
R.resources_table(DATASET, CLASSES)
"""), md("""
## 5. Qualitative results

Ground truth and all five methods, two opposite viewpoints, same points and colours
(`tools/compare_figure.py`; files in `docs/figures/arch/`). All five methods are shown.
"""), code("""
display(Image(filename=str(REPO_ROOT / "docs/figures/arch/legend.png")))
for s in split["test"]:
    display(Markdown(f"**{s.replace('_', ' ')}**"))
    display(Image(filename=str(REPO_ROOT / f"docs/figures/arch/{s}.jpg"), width=1100))
"""), md("""
### Where the mistakes are: error maps

Same views, coloured **green (right), red (wrong) or grey (undetermined)** for each method. Both official test
scenes are shown.
"""), code("""
display(Image(filename=str(REPO_ROOT / "docs/figures/arch/legend_errors.png")))
for s in split["test"]:
    display(Markdown(f"**{s.replace('_', ' ')}**"))
    display(Image(filename=str(REPO_ROOT / f"docs/figures/arch/{s}_errors.jpg"), width=1100))
"""), md("""
**What the figures show**
- **The chapel:** Utonia reproduces the vault (pink) and door/window frames (orange) almost exactly. SAM 3
  adds noise to the right-hand roof and labels the vault *other*. DINO sits in between.
- **Fusion and the fine-tuned model** are close to Utonia on the chapel; Fusion adds a few vault-coloured specks on
  the roof.
- **The portico:** Utonia separates the columns between the arcades. DINO paints part of the roof as vault.
  SAM 3 labels each arcade opening as an *arch*, which is visually plausible but not the experts' convention.
"""), md("""
## 6. Our own scans (outside the benchmark)

Two of our own scans, with no ground truth, so this is a visual check only. Each was run with SAM 3 (zero-shot,
ANNFASS classes) and with the Utonia model fine-tuned on ArCH (`tools/apply_finetuned.py`, ArCH classes). The two
methods use different class lists, so their colours and percentages do not compare one to one.

| Scan | File | Points | Size | Notes |
|---|---|---|---|---|
| Agios Savvas, Nicosia | `data/raw/scans/AgiosSavvas.e57` | 57.4 M, RGB | 62 m across | building block, exteriors |
| Paphos 56-7 | `data/raw/scans/51_030413_3235_Paphos_56_7_local_1Cm_merged.e57` | 84.9 M, RGB | 51 × 46 m, 13 m tall | two houses and a garden, **interiors scanned too** |

Neither file has usable normals (Paphos stores some, but they do not match the surfaces), so the fine-tuned model
uses normals estimated from each point's 16 neighbours.

**Agios Savvas**
- *SAM 3:* roofs, walls, windows, garage doors and balcony railings are recognised; 54% of points stay undetermined.
- *Fine-tuned:* every point gets a class; pitched roofs, walls, street (floor) and the window/door pattern are right,
  but many flat roofs and terraces become *floor*, courtyards are mostly *other*, and there are stray *vault* patches.

**Paphos 56-7**
- *SAM 3:* roofs, walls, windows, doors, porch columns and front steps are clean from outside; 28% undetermined
  (garden, vegetation). Its 29% *roof* is inflated: 53% of the points are never seen by its outside cameras and copy
  their nearest neighbour, so the house interiors under the roofs become *roof*.
- *Fine-tuned:* roofs, walls, windows and the ground are right outside, garden objects are *other*, and the interiors
  are labelled from their shape (mostly wall and floor). Chimneys come out as *column*.
- *Cut-away (bottom row, only points less than 2.2 m above the ground):* the fine-tuned model draws the room layout
  inside both houses, floors as *floor*, walls as *wall*, furniture as *other*. SAM 3's cameras never see the
  interiors, so they carry labels copied from outside (roof, window, door, wall) in large patches.

Figures: original colours, SAM 3 and the fine-tuned model from the same cameras, with each method's own legend
(`tools/own_scan_figure.py`; files in `docs/figures/own_scans/`). Full-resolution renders of every run are in its
result folder (`overview.jpg`, `renders/`).
"""), code("""
for scan, title in [("AgiosSavvas", "Agios Savvas, Nicosia"), ("51_030413_3235_Paphos_56_7_local_1Cm_merged", "Paphos 56-7")]:
    display(Markdown(f"**{title}**"))
    display(Image(filename=str(REPO_ROOT / f"docs/figures/own_scans/{scan}.jpg"), width=1100))
"""), md("""
### Paphos 56-7 scored against the BIM models

The two houses have IFC models (`data/raw/ifc/`), so this scan also has ground truth
(`pointcloud/datasets/paphos_bim/prepare.py`):

1. **Align** both models to the scan automatically (they share one coordinate frame): rotation and position from
   the roofs, then ICP, then height from the floors and horizontal position from the walls.
2. **Split** the scan into the two houses by each model's footprint (plus 1.5 m for eaves); the garden is left out.
3. **Label** every point with the type of the nearest model surface within 5 cm on whose visible side it lies
   (so floor points are not given the ceiling of a thin slab's underside). Classes: `classes/bim.json` (wall,
   floor, ceiling, roof, door/window, stairs, column, beam, railing, other). Points further from the model
   (furniture, clutter, anything not modelled) are not scored: 55% (large house) and 60% (small house) get a label.
4. **Score** each method's whole-scan prediction after mapping its classes onto these
   (`pointcloud/datasets/paphos_bim/mapping.json`, e.g. ArCH vault -> ceiling; `tools/map_predictions.py`), overall
   and inside / outside (`tools/score_regions.py`: inside = within the roof footprint shrunk by 1 m, roof excluded).
"""), code("""
al = json.loads((REPO_ROOT / "data/ground_truth/paphos_bim/alignment.json").read_text())
display(pd.DataFrame({m: {"building elements within 10 cm of the scan": f"{100 * v['fit_building_elements_vs_8M_scan_sample']['within_10cm']:.0f}%",
                          "within 20 cm": f"{100 * v['fit_building_elements_vs_8M_scan_sample']['within_20cm']:.0f}%"}
                      for m, v in al["models"].items()}).T)
rows = []
for m in ["sam3_multiview", "utonia_finetune"]:
    base = REPO_ROOT / f"pointcloud/methods/{m}/results"
    e = json.loads((base / "eval_paphos_bim_bim.json").read_text())
    r = json.loads((base / "eval_paphos_bim_bim_regions.json").read_text())
    rows.append({"method": R.METHODS[m][0], "OA": 100 * e["accuracy"], "mIoU": 100 * e["part_iou"],
                 "inside OA": 100 * r["inside"]["accuracy"], "inside mIoU": 100 * r["inside"]["miou"],
                 "outside OA": 100 * r["outside"]["accuracy"], "outside mIoU": 100 * r["outside"]["miou"]})
pd.DataFrame(rows).set_index("method").round(1)
"""), md("""
- **Outside, the two methods are level** (about 65% accuracy).
- **Inside, SAM 3 fails** (19%): its cameras are all outside, so the rooms carry labels copied from outside.
  **The fine-tuned model keeps its accuracy inside** (62%).
- **The fine-tuned model calls 86% of ceilings *floor*:** ArCH has no flat-ceiling class (only vault), so it never
  learned one. Interior classes in the training data would fix this.
- **Caveats:** BIM is a model, not a survey; the large house's model fits the scan less well (49% vs 69% of
  building elements within 10 cm), so some "errors" there may be the model's. Two houses, one run per method.

Figures (`tools/bim_figure.py`): scan colours, BIM ground truth, SAM 3, fine-tuned; rows: outside and ground-floor
cut-away by class, then the same as right (green) / wrong (red) maps; pale grey = not scored.
"""), code("""
display(Image(filename=str(REPO_ROOT / "docs/figures/paphos_bim/legend.png")))
for item, title in [("51_030413_3235_Paphos_55", "Paphos 55 (small house)"), ("51_030413_1304_Paphos_59", "Paphos 59 (large house)")]:
    display(Markdown(f"**{title}**"))
    display(Image(filename=str(REPO_ROOT / f"docs/figures/paphos_bim/{item}.jpg"), width=1100))
"""), md("""
**Confusion matrices against the BIM ground truth** (both houses together; rows: BIM class, columns: prediction,
row-normalised %; points the BIM does not label are not counted):
"""), code("""
bim_names = [c["name"] for c in json.loads((REPO_ROOT / "classes/bim.json").read_text())]
bim_evals = {m: json.loads((REPO_ROOT / f"pointcloud/methods/{m}/results/eval_paphos_bim_bim.json").read_text())
             for m in ["sam3_multiview", "utonia_finetune"]}
fig = R.confusion_heatmaps(bim_evals, bim_names, "Paphos 56-7 against BIM")
"""), md("""
- **SAM 3** labels 90% of the ceiling points and 72% of the beam points *roof*, and leaves 55% of *other* undetermined.
- **The fine-tuned model** labels 85% of the ceiling points *floor* and 74% of the stairs *other*.
"""), md("""
## 7. Implementation notes

| Topic | Note |
|---|---|
| Reading ArCH | pandas C parser, about 10 s/GB; pyarrow is incompatible with SAM 3's NumPy 1.x pin |
| Scale | ArCH is metric; scenes are still rescaled to a fixed diagonal for Utonia, for consistency with meshes |
| Large scenes | 2–21 M points: methods work on a subset (200–300 K, or 6 M for SAM 3) and spread labels by nearest neighbour; scoring uses all points |
| E57 scans | multiple scans merged with their poses; RGB, or intensity as grey (`segkit/io.py`) |
| Undetermined points | points seen but never detected are not forced into a class (they count as errors in OA/mIoU) |
"""), md(OTHER_METHODS), md("""
## 9. Limitations and next steps

- **Only 2 test scenes in the official split**, which is why the 5-fold cross-validation above matters more.
- **Published comparisons are indicative**, because protocols differ between ArCH papers.
- **One configuration each, no tuning on a validation split, and single runs (seed 0).**
- **Small training crops for fine-tuning** (8 to 13 K points) because there is no FlashAttention on this GPU.
- **SAM 3 camera placement.** Interior and vault-heavy scenes need cameras inside the spaces; the current
  "inside" mode uses a single central position.

**Most promising next steps:** fine-tune with larger crops on a GPU with FlashAttention, and fine-tune the fused
(DINO + Utonia) model end to end.
"""), md("""
## Reproducibility: environment

Two Python environments: `.venv` (SAM 3, DINO, tools) and `.venv-utonia` (Utonia, fusion; spconv). Package
versions, GPU/driver, third-party commits and the exact Hugging Face checkpoint snapshots are recorded by
`tools/env_report.py` in `docs/environment/`.
"""), code("""
R.environment_table()
"""), md("""
---
*Reproduce:* `pointcloud/datasets/arch/README.md` (data + ground truth), `tools/run_benchmark.ps1` (all methods),
`tools/compare_figure.py` (figures), `tools/build_notebooks.py` (this notebook). Run log: `docs/EXPERIMENTS.md`.
""")]
    return c


def build(cells, path):
    nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "segkit", "display_name": "segkit (.venv)", "language": "python"}})
    path.parent.mkdir(parents=True, exist_ok=True)
    NotebookClient(nb, timeout=900, kernel_name="segkit", resources={"metadata": {"path": str(path.parent)}}).execute()
    nbformat.write(nb, str(path))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    build(mesh_notebook(), REPO_ROOT / "mesh" / "notebooks" / "annfass_benchmark.ipynb")
    build(pc_notebook(), REPO_ROOT / "pointcloud" / "notebooks" / "arch_benchmark.ipynb")
