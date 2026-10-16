"""SAM 3 multi-view: zero-shot, text-prompted segmentation of point clouds and meshes.

Renders the data from many virtual cameras, asks SAM 3 to find each class by its
text prompts (classes/<name>.json), and votes the 2D masks back onto the 3D points
through the renderer's z-buffer. Meshes are sampled into points and the labels are
voted back onto faces.

Examples:
    python pointcloud/methods/sam3_multiview/segment.py data/raw/church.e57 --classes annfass --zoom 1.8
    python pointcloud/methods/sam3_multiview/segment.py nave.ply --views inside    # interior scan
    python pointcloud/methods/sam3_multiview/segment.py church.las --render-only   # check framing, no SAM 3
    python pointcloud/methods/sam3_multiview/segment.py church.las --relabel --min-score 0.1  # re-threshold
    python mesh/methods/sam3_multiview/segment.py facade.obj --up y                # Y-up mesh
    python -m segkit.methods.sam3_multiview <any input>                            # routed by input type

Output: <mesh|pointcloud>/methods/sam3_multiview/results/<input name>_<classes>/, chosen by the
input type (see segkit/outputs.py), plus
    scores.npz   per-point mean class scores, for --relabel
    views/       renders and SAM 3 overlays (--save-views / --render-only)
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from segkit import REPO_ROOT, UNDETERMINED, results_dir
from segkit.classes import load_classes
from segkit.io import is_point_cloud, load_mesh, read_point_cloud, sample_mesh
from segkit.labels import colors_for, fill_from_neighbours
from segkit.outputs import write_result
from segkit.render import make_cameras, point_spacing, render, to_z_up

METHOD = "sam3_multiview"


def rel_to_repo(path):
    """Repo-relative path when the input lives in the repo (e.g. data/raw/...), else absolute."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------- SAM 3
def load_sam3(threshold):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    return Sam3Processor(build_sam3_image_model(), confidence_threshold=threshold)


def class_scores(processor, image, classes):
    """(C, H, W) best weighted score per pixel and class for one rendered view."""
    if torch.cuda.is_available():  # SAM 3 is built to run under bf16 autocast
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return _class_scores(processor, image, classes)
    return _class_scores(processor, image, classes)


def _class_scores(processor, image, classes):
    from PIL import Image

    state = processor.set_image(Image.fromarray(image))
    H, W = image.shape[:2]
    out = torch.zeros((len(classes), H, W), device="cuda" if torch.cuda.is_available() else "cpu")
    for c, cls in enumerate(classes):
        for prompt in cls["prompts"]:
            res = processor.set_text_prompt(prompt=prompt, state=state)
            if len(res["scores"]) == 0:
                continue
            masks = res["masks"].squeeze(1).float()                     # (K,H,W)
            s = (masks * res["scores"].float().view(-1, 1, 1)).amax(0)  # (H,W)
            out[c] = torch.maximum(out[c], s.to(out.device) * cls.get("weight", 1.0))
        processor.reset_all_prompts(state)
    return out


# ----------------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="point cloud (.ply/.las/.laz/.e57/.txt) or mesh (.obj/.glb/.ply/.fbx)")
    ap.add_argument("--out", default=None, help="output folder (default: <mesh|pointcloud>/methods/sam3_multiview/results/<name>_<classes>)")
    ap.add_argument("--classes", default="arch", help="class list name in classes/ or a .json path")
    ap.add_argument("--views", choices=["orbit", "inside", "both"], default="orbit")
    ap.add_argument("--azimuths", type=int, default=12, help="camera directions per ring")
    ap.add_argument("--fov", type=float, default=50.0, help="orbit camera field of view (deg)")
    ap.add_argument("--zoom", type=float, default=1.0, help="orbit cameras closer (>1) so the building fills the frame")
    ap.add_argument("--eye-height", type=float, default=1.7, help="inside cameras: metres above floor")
    ap.add_argument("--size", type=int, default=1008, help="render resolution (SAM 3 native: 1008)")
    ap.add_argument("--up", choices=["z", "y"], default="z")
    ap.add_argument("--max-points", type=int, default=6_000_000, help="points rendered; the rest copy neighbours")
    ap.add_argument("--mesh-points", type=int, default=4_000_000, help="points sampled from a mesh")
    ap.add_argument("--threshold", type=float, default=0.4, help="SAM 3 detection confidence")
    ap.add_argument("--min-score", type=float, default=0.05,
                    help="mean class score below this -> 'other' class, or undetermined if there is none")
    ap.add_argument("--relabel", action="store_true",
                    help="reuse scores.npz from a previous run (new --min-score, no SAM 3, seconds)")
    ap.add_argument("--save-views", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="only write the renders, skip SAM 3")
    return ap.parse_args()


def main(modality=None):
    """modality: the entry point's folder (mesh/pointcloud); None = decide from the input."""
    args = parse_args()
    import time
    t_start = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    classes = load_classes(args.classes)
    names = [c["name"] for c in classes]
    other = next((i for i, c in enumerate(classes) if not c["prompts"]), None)
    src = Path(args.input)
    data_kind = "pointcloud" if is_point_cloud(src) else "mesh"
    if modality and modality != data_kind:
        print(f"note: {src.name} is a {data_kind}; results go to {data_kind}/ (ran from {modality}/)")
    out = Path(args.out) if args.out else results_dir(METHOD, data_kind) / f"{src.stem}_{Path(str(args.classes)).stem}"
    (out / "views").mkdir(parents=True, exist_ok=True)

    # ---- load: point cloud as is, mesh sampled into points (seeded, so --relabel lines up)
    mesh = face_index = None
    if data_kind == "pointcloud":
        xyz_all, rgb_all, _, _ = read_point_cloud(src)
    else:
        mesh = load_mesh(src)
        xyz_all, face_index, rgb_all = sample_mesh(mesh, args.mesh_points)
    if rgb_all is None:
        print("warning: no colour found; rendering grey (SAM 3 works much better with colour)")
        rgb_all = np.full((len(xyz_all), 3), 180, np.uint8)
    n_all = len(xyz_all)
    sub = np.arange(n_all)
    if n_all > args.max_points:
        sub = np.sort(np.random.default_rng(0).choice(n_all, args.max_points, replace=False))
    print(f"{src.name}: {n_all} points, rendering {len(sub)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xyz_r = to_z_up(xyz_all[sub], args.up)
    xyz_r = xyz_r - xyz_r.mean(0)
    xyz = torch.as_tensor(xyz_r, dtype=torch.float32, device=dev)
    rgb = torch.as_tensor(rgb_all[sub], device=dev)
    spacing = point_spacing(xyz_r)
    cams = make_cameras(xyz_r, args.views, args.fov, args.azimuths, args.eye_height, args.zoom)
    print(f"point spacing ~{spacing * 100:.1f} cm, {len(cams)} views ({args.views})")

    # ---- score: render each view, run SAM 3, accumulate per-point class scores
    if args.relabel:
        z = np.load(out / "scores.npz")
        assert len(z["sub"]) == len(sub), "point count changed since the scored run; rerun without --relabel"
        mean, seen = z["mean"].astype(np.float32), z["seen"]
    else:
        processor = None if args.render_only else load_sam3(args.threshold)
        votes = torch.zeros((len(sub), len(classes)), device=dev)
        seen = torch.zeros(len(sub), device=dev)
        for v, cam in enumerate(cams):
            img, idmap = render(xyz, rgb, cam, args.size, spacing)
            if args.render_only or args.save_views:
                from PIL import Image

                Image.fromarray(img).save(out / "views" / f"view_{v:03d}.jpg", quality=90)
            if args.render_only:
                continue
            scores = class_scores(processor, img, classes).to(dev)  # (C,H,W)
            hit = idmap >= 0
            pts = idmap[hit]
            votes.index_put_((pts,), scores[:, hit].T, accumulate=True)
            seen.index_put_((pts,), torch.ones_like(pts, dtype=seen.dtype), accumulate=True)
            if args.save_views:
                from PIL import Image

                best, lab = scores.max(0)
                best, lab = best.cpu().numpy(), lab.cpu().numpy()
                ov = colors_for(np.where(best > 0, lab, -1))
                blend = np.where((best > 0)[..., None], (0.5 * img + 0.5 * ov).astype(np.uint8), img)
                Image.fromarray(blend).save(out / "views" / f"view_{v:03d}_labels.jpg", quality=90)
            print(f"  view {v + 1}/{len(cams)}: {int(hit.sum())} px on surface")
        if args.render_only:
            print(f"renders written to {out / 'views'}")
            return
        mean = (votes / seen.clamp(min=1).unsqueeze(1)).cpu().numpy()
        seen = seen.cpu().numpy()
        np.savez_compressed(out / "scores.npz", mean=mean.astype(np.float16), seen=seen, sub=sub)

    # ---- label: best mean score; weak -> 'other' (or undetermined); unseen -> copy neighbours
    label = mean.argmax(1)
    best = mean.max(1)
    UNSEEN = -2
    label[(seen > 0) & (best < args.min_score)] = other if other is not None else UNDETERMINED
    label[seen == 0] = UNSEEN
    labels = np.full(n_all, UNSEEN, np.int64)
    labels[sub] = label
    labels = fill_from_neighbours(xyz_all, labels, missing=UNSEEN)

    counts = write_result(out, xyz_all, labels, names, mesh=mesh, face_index=face_index, up=args.up,
                          run_info={"method": METHOD, "modality": data_kind, **vars(args), "input": rel_to_repo(src),
                                    "points": n_all, "views": len(cams),
                                    "unseen_fraction": float(np.mean(seen == 0)),
                                    "undetected_fraction": float(np.mean((seen > 0) & (best < args.min_score))),
                                    "seconds": round(time.time() - t_start, 1),
                                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None})
    print("class counts:", counts)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
