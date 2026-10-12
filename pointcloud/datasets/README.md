# Point cloud datasets

None prepared yet. A dataset folder here should follow `mesh/datasets/annfass/`:
`split.json`, a label mapping to a class list in `classes/`, and a `prepare.py` that writes
ground truth to `data/ground_truth/<dataset>/<scan>/` (`<scan>.ply` with a per-point `label`).

Candidate: **ArCH** (<https://archdataset.polito.it>), 17 annotated heritage point clouds,
classes as in `classes/arch.json`.
