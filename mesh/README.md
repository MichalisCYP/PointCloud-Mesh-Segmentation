# Mesh segmentation

| Folder | |
|---|---|
| `datasets/annfass/` | ANNFASS: 30 Cypriot heritage buildings, expert part labels, paper split (10 test buildings) |
| `methods/sam3_multiview/` | zero-shot SAM 3 multi-view on meshes; `results/` holds ANNFASS and other mesh runs |

Mesh inputs: `.obj .glb .gltf .ply` (with faces) and `.fbx` (converted with Blender). Methods
sample the surface into points, label them, and vote labels back onto faces, so every result
has a per-face `mesh_labelled.ply` that `tools/evaluate.py` compares with ground truth.

Current benchmark numbers: `docs/EXPERIMENTS.md`.
