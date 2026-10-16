# Dataset: ArCH

Architectural Cultural Heritage point clouds (Matrone et al. 2020, ISPRS Archives XLIII-B2;
<https://archdataset.polito.it>, CC BY-NC-SA 4.0). TLS / photogrammetry scans of Italian and
European heritage scenes, translated near the origin, subsampled to ~1–1.5 cm.

| | |
|---|---|
| Split | official: 15 training scenes, 2 test scenes (`split.json`) |
| Classes | 10: arch, column, moldings, floor, door_window, wall, stairs, vault, roof, other (`classes/arch.json`, same ids as the files) |
| Points | x y z r g b label nx ny nz (`.txt`, no header) |
| Metrics | overall accuracy (OA), mIoU over classes, per-class IoU (all test points) |

## Get the data

Request access with the form on <https://archdataset.polito.it/download/>; you receive FTP
credentials. Download `ArCH_labelled/Training` and `ArCH_labelled/Test` into
`data/raw/ArCH/Training` and `data/raw/ArCH/Test` (11 GB; the server allows one transfer at a time,
~0.6 MB/s). Keep the credentials outside the repo.

## Prepare, run, evaluate

```bat
.venv\Scripts\python.exe pointcloud\datasets\arch\prepare.py          :: -> data\ground_truth\arch\<scene>\<scene>.npz
.venv\Scripts\python.exe tools\run_dataset.py --method sam3_multiview --dataset arch --classes arch -- --views both
.venv\Scripts\python.exe pointcloud\methods\dinov3_probe\segment.py
.venv-utonia\Scripts\python.exe pointcloud\methods\utonia_probe\segment.py
```

Published results use different protocols (some 5-fold over scenes, some on the official test set),
so compare with care; e.g. DSC-Net 2024 reports 55.8 mIoU on ArCH.
