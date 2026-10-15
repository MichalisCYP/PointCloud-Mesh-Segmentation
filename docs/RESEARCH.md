# Methods landscape

_Updated 2026-10-15. Background survey of candidates. **The chosen scope and the plan are in
[`PLAN.md`](PLAN.md)** (3 state-of-the-art semantic methods: SAM 3 multi-view, Utonia, DINOv3 + classifier);
part segmenters and classic networks below are context, not planned work. Numbers: `EXPERIMENTS.md`._

Goal: find the best method for semantic segmentation of heritage buildings into architectural
elements, separately for **meshes** (benchmark: ANNFASS, 16 classes, paper split) and
**point clouds** (benchmark: ArCH, to be prepared).

## Benchmarks

| Benchmark | Modality | Content | Protocol | Reference to beat | Status |
|---|---|---|---|---|---|
| **ANNFASS** (Artopoulos et al. 2023) | mesh | 30 Cypriot buildings, expert part labels | 20 train / 10 test, 16 classes, accuracy + part IoU + shape IoU | MID-FC fine-tuned: acc 68.5, part IoU 28.0, shape IoU 24.8 | Ground truth ready (`mesh/datasets/annfass/`) |
| **ArCH** (Matrone et al. 2020) | point cloud | 17 annotated heritage scenes, 10 classes | scene split (to fix); mIoU, OA | DSC-Net 55.8 mIoU (2024); protocols differ between papers | Paper in `docs/papers/`, data not downloaded (`data/raw/ArCH/` empty) |

## Candidate methods

Legend: ✅ run · 🟡 implemented / set up, not run · ⬜ not started

### Meshes (ANNFASS)

| Method | Type | Why a candidate | Needs | Status |
|---|---|---|---|---|
| **sam3_multiview** | zero-shot, text-prompted (SAM 3 on renders, voted to faces) | No training; names classes directly | SAM 3 weights | ✅ 2/10 buildings, full run in progress |
| sam3_multiview + region voting | zero-shot | Fixes speckle and unseen points (≈45%) by labelling faces / patches as wholes | code change | ⬜ |
| **P3-SAM → SAM 3 naming** | zero-shot parts + names | P3-SAM (Tencent Hunyuan3D-Part, 2025) is the strongest open native-3D part segmenter (reports 59.9 vs PartField 53.9 IoU on PartObjaverse-Tiny); parts are whole elements, SAM 3 names them | Hunyuan3D-Part code + weights | ⬜ |
| PartField → SAM 3 naming | zero-shot parts + names | NVIDIA, fast, hierarchical; widely used baseline | PartField code + weights | ⬜ |
| PartSAM (ICLR 2026) | promptable parts | Reports large gains over PartField/Point-SAM | code availability to check | ⬜ |
| **Utonia / Sonata (PTv3) fine-tuned on ANNFASS train** | supervised, same protocol as the paper | Pointcept's newest encoder (Utonia, ICML 2026); linear-probe ≈ full PTv3 training on ScanNet; direct comparison with the paper's fine-tuned network | Pointcept env (WSL2 recommended), 20 train buildings sampled to points | 🟡 Sonata configs exist (`pointcloud/methods/ptv3_sonata`) |
| Geometric rules | classical baseline | Planes + orientation → wall/roof/floor; sanity floor for any paper | none | ⬜ |

### Point clouds (ArCH, plus own scans)

| Method | Type | Why a candidate | Needs | Status |
|---|---|---|---|---|
| **sam3_multiview** | zero-shot | Same pipeline as meshes; worked visually on Agios Savvas | — | ✅ qualitative only (no ground truth) |
| **Utonia / Sonata / PTv3** fine-tuned on ArCH train | supervised | State of the art backbone family; ArCH has its own training scenes | Pointcept env, ArCH data | 🟡 set up |
| DSC-Net / KPConv / RandLA-Net | supervised, published on ArCH | Reproduce published ArCH numbers for a fair reference | their code | ⬜ (optional) |
| Open-vocabulary 3D (OpenScene, GeoGuide, ...) | zero-shot | Text queries without rendering | posed images or 2D features | ⬜ (lower priority) |

## Recommended order

1. **Finish sam3_multiview on all 10 ANNFASS test buildings** (running) → first full comparison with the paper.
2. **Region / face voting** in sam3_multiview → same benchmark, measures the gain.
3. **P3-SAM parts + SAM 3 naming** → best-candidate zero-shot hybrid for meshes.
4. **Utonia/Sonata fine-tuned on ANNFASS train** → supervised comparison under the paper's exact protocol (needs Pointcept, best under WSL2 on this PC).
5. **ArCH**: download into `data/raw/ArCH/`, add `pointcloud/datasets/arch/` (split + ground truth), then run 1 and 4 on point clouds.

Hardware note: Quadro RTX 6000 (Turing, 24 GB): no FlashAttention (PTv3/Utonia run with `enable_flash=False`, slower but fine); SAM 3 runs in ~5 s per view.

## Sources

- ANNFASS: Artopoulos et al. 2023, J. Cultural Heritage 63 (`docs/papers/`)
- ArCH: Matrone et al. 2020, [ISPRS Archives XLIII-B2](https://isprs-archives.copernicus.org/articles/XLIII-B2-2020/1419/2020/isprs-archives-XLIII-B2-2020-1419-2020.pdf); DSC-Net 2024, [Heritage Science](https://www.nature.com/articles/s40494-024-01367-2); weak supervision on ArCH, [Heritage Science 2024](https://www.nature.com/articles/s40494-024-01353-8)
- P3-SAM: [arXiv 2509.06784](https://arxiv.org/pdf/2509.06784) · PartSAM: [arXiv 2509.21965](https://arxiv.org/pdf/2509.21965) · SAMPart3D: [arXiv 2411.07184](https://arxiv.org/pdf/2411.07184) · GeoSAM2: [arXiv 2508.14036](https://arxiv.org/pdf/2508.14036)
- Utonia: [arXiv 2603.03283](https://arxiv.org/pdf/2603.03283) · Concerto: [arXiv 2510.23607](https://arxiv.org/pdf/2510.23607) · [Pointcept](https://github.com/pointcept/pointcept)
- SAM 3: [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
