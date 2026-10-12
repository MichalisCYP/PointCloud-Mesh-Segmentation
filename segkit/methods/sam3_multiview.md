# Method: SAM 3 multi-view (zero-shot)

Implementation: `segkit/methods/sam3_multiview.py`, shared by `mesh/methods/sam3_multiview/` and
`pointcloud/methods/sam3_multiview/` (results go to the folder matching the input type).

No training, no labelled data. Classes are text prompts (`classes/*.json`).

1. Render the point cloud (or a mesh sampled into points) from virtual cameras: rings around the building (`--views orbit`) and/or from its centre (`--views inside`).
2. SAM 3 finds every class in every render from its prompts, giving a confidence per pixel and class.
3. A z-buffer records which 3D point each pixel shows; the pixel scores are added to that point. Each point takes the class with the best mean score over the views that see it.
4. Points seen but never detected become `other` (if the class list has one) or undetermined (`-1`). Points never seen copy their nearest labelled neighbour. Mesh faces take the majority label of their points.

## Setup and run

Windows: `envs\sam3\install.bat` (Linux: `envs/sam3/setup.sh`). Needs access to the gated weights at <https://huggingface.co/facebook/sam3> and `hf auth login`.

```bat
pointcloud\methods\sam3_multiview\segment.bat data\raw\church.e57 --classes annfass --zoom 1.8
mesh\methods\sam3_multiview\segment.bat data\raw\building.fbx --classes annfass
.venv\Scripts\python.exe -m segkit.methods.sam3_multiview --help
```

| Option | Use |
|---|---|
| `--classes annfass` | class list from `classes/` (default `arch`) |
| `--views orbit/inside/both` | exteriors: `orbit`; single interiors: `inside` |
| `--zoom 1.8` | cameras closer when the building is small in the frame (check with `--render-only`) |
| `--up y` | Y-up meshes (not needed for FBX, converted Z-up by Blender) |
| `--render-only` | write renders only, no SAM 3: check framing first |
| `--relabel --min-score 0.1` | recompute labels from the saved `scores.npz` in seconds |
| `--threshold` | SAM 3 detection confidence (default 0.4) |

Results: `<mesh|pointcloud>/methods/sam3_multiview/results/<input>_<classes>/` (format in `docs/ADDING_METHODS.md`). Extra outputs: `scores.npz` (per-point class scores, for `--relabel`), `views/` (renders and SAM 3 overlays with `--save-views`).

## Known limitations

- **Coverage:** at high point density many points never win a pixel and copy a neighbour (≈43–47% on our runs); boundaries are the least reliable part.
- **Appearance, not geometry:** shape-defined classes (mouldings, ornament, buttress, beams) are hard; colour matters a lot.
- **Independent views, per-point voting:** gives speckle instead of clean elements.

Planned improvements: per-face / superpoint voting, rendering face ids for meshes, SAM 3 video tracking across the orbit.

Speed on a Quadro RTX 6000 (no Flash Attention on Turing): ~5 s per view with 10 classes, ~8 s with 16.
