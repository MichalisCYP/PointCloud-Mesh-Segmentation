# Point cloud segmentation

| Folder | |
|---|---|
| `datasets/` | point-cloud benchmarks (none prepared yet; ArCH is the natural candidate) |
| `methods/sam3_multiview/` | zero-shot SAM 3 multi-view on point clouds; `results/` holds Agios Savvas and other scans |
| `methods/ptv3_sonata/` | supervised Point Transformer V3 + Sonata (Pointcept); set up, not run |

Point cloud inputs: `.e57 .las .laz .ply .txt`. Colour (RGB) matters a lot for the image-based method;
scans without RGB fall back to intensity as grey.
