"""Ground truth for a scan from its BIM models (IFC): align, cut per building, label every point.

    .venv\\Scripts\\python.exe pointcloud\\datasets\\paphos_bim\\prepare.py

Defaults: scan data/raw/scans/51_030413_3235_Paphos_56_7_local_1Cm_merged.e57 and every .ifc in data/raw/ifc/
(the Paphos 55 and 59 houses, which share one coordinate frame). Steps:

1. Sample the IFC surfaces (IfcOpenShell, world coordinates), one class per triangle (rules below).
2. Align all models to the scan in one rigid transform: the highest roof onto the highest roof, a rotation
   search on top-down roof height rasters (1 degree steps, FFT for the shift), then ICP; then ICP per model, then
   a per-model refinement: height from the floors, horizontal position and rotation from the walls.
3. Cut the scan: a point belongs to a building when it lies inside that model's footprint (walls and roof,
   widened by 1.5 m for eaves); the rest (garden, street) is left out.
4. Label: each point takes the class of the nearest model surface within --tol (5 cm) on whose visible side it
   lies (at most --side-tol, 3 cm, behind it), so floor points do not take the ceiling class of a thin slab's
   underside; points further away
   (furniture, clutter, anything not modelled) are -1, "undetermined", and are not scored.

Writes data/ground_truth/paphos_bim/<building>/<building>.npz (coord, color, label, instance, source_index
into the full scan), meta.json, split.json (all buildings are test items), alignment.json (4x4 transform
and fit per model) and alignment.png (plan view: model points below 2.5 m, green within 10 cm of the scan).

Class rules (classes/bim.json): walls -> wall; slab faces pointing up -> floor, down -> ceiling, sideways ->
wall; roof slabs, IfcRoof, roof-tile IfcPlate -> roof; IfcCovering CEILING -> ceiling, FLOORING -> floor;
IfcDoor, IfcWindow -> door_window; IfcStair(Flight) -> stairs; IfcColumn and proxies named like columns
(Υποστύλωμα) -> column; IfcBeam, IfcMember -> beam; IfcRailing and proxies named like balusters/railings
(Μπάλουστρα, Κάγκελα) -> railing; any other element -> other.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from segkit import REPO_ROOT
from segkit.classes import class_names
from segkit.io import read_point_cloud

HERE = Path(__file__).resolve().parent
OUT = REPO_ROOT / "data" / "ground_truth" / "paphos_bim"
SKIP = {"IfcOpeningElement", "IfcSpace", "IfcSite", "IfcBuilding", "IfcBuildingStorey", "IfcAnnotation",
        "IfcElementAssembly", "IfcGrid", "IfcVirtualElement"}


def ifc_triangles(path, names):
    """(triangles (N,3,3), class index per triangle, element index per triangle) for one IFC, world coords (m)."""
    import ifcopenshell
    import ifcopenshell.geom

    f = ifcopenshell.open(str(path))
    st = ifcopenshell.geom.settings()
    st.set(st.USE_WORLD_COORDS, True)
    idx = {n: i for i, n in enumerate(names)}
    tris, cls, inst, elements = [], [], [], []
    it = ifcopenshell.geom.iterator(st, f, 8)
    if it.initialize():
        while True:
            s = it.get()
            e = f.by_id(s.id)
            name = e.Name or ""
            if s.type not in SKIP and "Neighbouring" not in name:
                v = np.array(s.geometry.verts).reshape(-1, 3)
                fc = np.array(s.geometry.faces).reshape(-1, 3)
                if len(fc):
                    t = v[fc]
                    nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                    nz = nz[:, 2] / np.maximum(np.linalg.norm(nz, axis=1), 1e-12)
                    pre = str(getattr(e, "PredefinedType", "") or "")
                    if s.type in ("IfcWall", "IfcWallStandardCase", "IfcCurtainWall"):
                        c = np.full(len(t), idx["wall"])
                    elif s.type == "IfcSlab" and pre != "ROOF":
                        c = np.where(nz > 0.7, idx["floor"], np.where(nz < -0.7, idx["ceiling"], idx["wall"]))
                    elif s.type in ("IfcRoof", "IfcPlate") or (s.type == "IfcSlab" and pre == "ROOF"):
                        c = np.full(len(t), idx["roof"])
                    elif s.type == "IfcCovering":
                        c = np.full(len(t), idx["ceiling"] if pre == "CEILING" else idx["floor"] if pre == "FLOORING" else idx["other"])
                    elif s.type in ("IfcDoor", "IfcWindow"):
                        c = np.full(len(t), idx["door_window"])
                    elif s.type in ("IfcStair", "IfcStairFlight"):
                        c = np.full(len(t), idx["stairs"])
                    elif s.type == "IfcColumn" or "Υποστύλωμα" in name:
                        c = np.full(len(t), idx["column"])
                    elif s.type in ("IfcBeam", "IfcMember"):
                        c = np.full(len(t), idx["beam"])
                    elif s.type == "IfcRailing" or "Μπάλουστρα" in name or "Κάγκελα" in name:
                        c = np.full(len(t), idx["railing"])
                    else:
                        c = np.full(len(t), idx["other"])
                    tris.append(t)
                    cls.append(c)
                    inst.append(np.full(len(t), len(elements)))
                    elements.append({"type": s.type, "name": name, "guid": e.GlobalId})
            if not it.next():
                break
    return np.concatenate(tris), np.concatenate(cls), np.concatenate(inst), elements


def sample_surface(tris, n, seed=0):
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tris), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    fl = u + v > 1
    u[fl], v[fl] = 1 - u[fl], 1 - v[fl]
    t = tris[pick]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0]), pick, area.sum()


def apply(M, x):
    return x @ M[:3, :3].T + M[:3, 3]


def icp(X, tree, S, thresholds):
    """Rigid ICP of X onto S (point-to-point); returns the 4x4 transform."""
    M = np.eye(4)
    for thr in thresholds:
        Y = apply(M, X)
        d, j = tree.query(Y, distance_upper_bound=thr, workers=-1)
        ok = np.isfinite(d)
        a, b = Y[ok], S[j[ok]]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = R, cb - R @ ca
        M = step @ M
    return M


def refine(M, pts, cls, tree, S, names, thresholds=(0.4, 0.3, 0.2, 0.15, 0.1, 0.08, 0.06)):
    """Height from horizontal surfaces, horizontal position from walls (ICP on everything lets height drift,
    because walls fix x/y but not z). Alternates a median z shift (floors, ceilings, roofs) and a 2D rigid fit
    (walls, doors, windows), with a shrinking match distance."""
    hor = cls == names.index("floor")  # height from floors: the cleanest surfaces in a laser scan
    if hor.sum() < 1000:
        hor = np.isin(cls, [names.index(c) for c in ("floor", "ceiling", "roof")])
    ver = np.isin(cls, [names.index(c) for c in ("wall", "door_window")])
    M = M.copy()
    for thr in thresholds:
        q = apply(M, pts[hor])
        d, j = tree.query(q, distance_upper_bound=thr, workers=-1)
        ok = np.isfinite(d)
        if ok.sum() > 100:
            step = np.eye(4)
            step[2, 3] = np.median(S[j[ok], 2] - q[ok, 2])
            M = step @ M
        q = apply(M, pts[ver])
        d, j = tree.query(q, distance_upper_bound=thr, workers=-1)
        ok = np.isfinite(d)
        if ok.sum() > 100:
            a, b = q[ok, :2], S[j[ok], :2]
            ca, cb = a.mean(0), b.mean(0)
            U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
            R = Vt.T @ np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            step = np.eye(4)
            step[:2, :2], step[:2, 3] = R, cb - R @ ca
            M = step @ M
    return M


def coarse(P, S, g, res=0.25, extent=100.0, roof_above=4.5):
    """Rotation about z + shift + z offset putting the model's roofs on the scan's roofs (top-down height rasters)."""
    shape = (int(extent / res),) * 2
    lo = np.array([-extent / 2] * 2)

    def heights(xyz, c):
        """Top-down raster of heights above the scan's ground, roofs only (> roof_above)."""
        q = ((xyz[:, :2] - c - lo) / res).astype(int)
        ok = (q >= 0).all(1) & (q[:, 0] < shape[0]) & (q[:, 1] < shape[1])
        im = np.zeros(shape)
        np.maximum.at(im, (q[ok, 0], q[ok, 1]), xyz[ok, 2] - g)
        return np.where(im > roof_above, im, 0)

    def topr(xyz, c):
        im = heights(xyz, c)
        return im - im[im > 0].mean() * (im > 0)

    sc, pc = S[:, :2].mean(0), P[:, :2].mean(0)
    dz = heights(S, sc).max() + g - P[:, 2].max()  # highest roof onto highest roof
    FA = np.fft.rfft2(topr(S, sc))
    best = (-np.inf, 0.0, np.zeros(2))
    for ang in np.arange(0, 360, 1.0):
        t = np.radians(ang)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        Pr = P.copy()
        Pr[:, :2] = (P[:, :2] - pc) @ R.T + sc
        Pr[:, 2] += dz
        cc = np.fft.irfft2(FA * np.conj(np.fft.rfft2(topr(Pr, sc))), s=shape)
        k = np.unravel_index(np.argmax(cc), shape)
        if cc[k] > best[0]:
            sh = np.array([k[0] if k[0] < shape[0] // 2 else k[0] - shape[0],
                           k[1] if k[1] < shape[1] // 2 else k[1] - shape[1]]) * res
            best = (cc[k], ang, sh)
    _, ang, sh = best
    t = np.radians(ang)
    M = np.eye(4)
    M[:2, :2] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    M[:2, 3] = sc + sh - M[:2, :2] @ pc
    M[2, 3] = dz
    return M, ang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default=str(REPO_ROOT / "data/raw/scans/51_030413_3235_Paphos_56_7_local_1Cm_merged.e57"))
    ap.add_argument("--ifc", nargs="*", default=None, help="IFC files (default: every .ifc in data/raw/ifc/)")
    ap.add_argument("--tol", type=float, default=0.05, help="max distance (m) from a model surface for a point to get its class")
    ap.add_argument("--side-tol", type=float, default=0.03,
                    help="how far (m) a point may lie behind a model face and still take its class (thin slabs: floor vs ceiling)")
    ap.add_argument("--spacing", type=float, default=0.03, help="model surface sample spacing (m) for labelling")
    a = ap.parse_args()
    t0 = time.time()
    names = class_names("bim")
    ifcs = [Path(p) for p in a.ifc] if a.ifc else sorted((REPO_ROOT / "data" / "raw" / "ifc").glob("*.ifc"))
    OUT.mkdir(parents=True, exist_ok=True)

    models = []
    for p in ifcs:
        tris, cls, inst, elements = ifc_triangles(p, names)
        models.append(dict(name=p.stem, tris=tris, cls=cls, inst=inst, elements=elements))
        print(f"{p.name}: {len(elements)} elements, {len(tris):,} triangles ({time.time() - t0:.0f}s)", flush=True)

    full, rgb, _, _ = read_point_cloud(a.scan)
    print(f"scan: {len(full):,} points ({time.time() - t0:.0f}s)", flush=True)
    S = full[np.random.default_rng(0).choice(len(full), 2_000_000, replace=False)]
    g = np.percentile(S[:, 2], 2)
    tree = cKDTree(S)

    # 1-2. align: all models together, then each on its own
    samples = [sample_surface(m["tris"], 250_000, seed=1 + k) for k, m in enumerate(models)]
    P = np.concatenate([s[0] for s in samples])
    M0, ang = coarse(P, S, g)
    M0 = icp(apply(M0, P), tree, S, [0.8, 0.5, 0.3, 0.2, 0.15, 0.1]) @ M0
    report = {"scan": str(Path(a.scan).relative_to(REPO_ROOT)).replace("\\", "/"), "coarse_rotation_deg": float(ang), "models": {}}
    S8 = full[np.random.default_rng(1).choice(len(full), 8_000_000, replace=False)]  # denser sample for the fine steps
    tree8 = cKDTree(S8)
    for m, (pts, pick, area) in zip(models, samples):
        building = np.isin(m["cls"][pick], [names.index(c) for c in ("wall", "roof", "door_window", "ceiling", "beam")])
        m["M"] = icp(apply(M0, pts[building]), tree, S, [0.4, 0.3, 0.2, 0.15, 0.1, 0.08, 0.06, 0.05, 0.04, 0.04]) @ M0
        m["M"] = refine(m["M"], pts, m["cls"][pick], tree8, S8, names)
        d, _ = tree8.query(apply(m["M"], pts[building]), workers=-1)
        fit = {f"within_{int(t * 100)}cm": round(float((d < t).mean()), 3) for t in (0.05, 0.1, 0.2)}
        report["models"][m["name"]] = {"transform": m["M"].round(6).tolist(), "fit_building_elements_vs_8M_scan_sample": fit,
                                        "surface_m2": round(float(area))}
        print(f"{m['name']}: aligned, building elements within 5/10/20 cm of an 8 M scan sample: "
              f"{fit['within_5cm']:.0%} / {fit['within_10cm']:.0%} / {fit['within_20cm']:.0%}", flush=True)

    # 3. cut: footprint of each model (walls + roof), widened by 1.5 m
    res = 0.25
    lo = full[:, :2].min(0)
    shape = tuple((np.ptp(full[:, :2], 0) / res).astype(int) + 1)
    owner = np.full(shape, -1, np.int8)
    for k, (m, (pts, pick, _)) in enumerate(zip(models, samples)):
        keep = np.isin(m["cls"][pick], [names.index("wall"), names.index("roof")])
        q = ((apply(m["M"], pts[keep])[:, :2] - lo) / res).astype(int)
        q = q[(q >= 0).all(1) & (q[:, 0] < shape[0]) & (q[:, 1] < shape[1])]
        fp = np.zeros(shape, bool)
        fp[q[:, 0], q[:, 1]] = True
        fp = ndimage.binary_dilation(ndimage.binary_fill_holes(ndimage.binary_closing(fp, iterations=4)), iterations=int(1.5 / res))
        owner[fp & (owner < 0)] = k
    qi = ((full[:, :2] - lo) / res).astype(int)
    point_owner = owner[qi[:, 0], qi[:, 1]]

    # 4. label each building's points from its own model surface
    split = {"_doc": "BIM (IFC) ground truth for the Paphos 56-7 scan, one item per house; all test (no training split).",
             "train": [], "test": []}
    for k, m in enumerate(models):
        idx = np.flatnonzero(point_owner == k)
        area = 0.5 * np.linalg.norm(np.cross(m["tris"][:, 1] - m["tris"][:, 0], m["tris"][:, 2] - m["tris"][:, 0]), axis=1).sum()
        n = int(min(area / a.spacing ** 2, 40_000_000))
        pts, pick, _ = sample_surface(m["tris"], n, seed=100 + k)
        P = apply(m["M"], pts)
        t = m["tris"]
        nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)) @ m["M"][:3, :3].T
        mt = cKDTree(P)
        label = np.full(len(idx), -1, np.int8)
        instance = np.full(len(idx), -1, np.int32)
        for s in range(0, len(idx), 4_000_000):  # nearest surface on whose visible side the point lies (thin slabs)
            X = full[idx[s:s + 4_000_000]]
            d, j = mt.query(X, k=8, distance_upper_bound=a.tol, workers=-1)
            jj = np.minimum(j, len(P) - 1)
            side = np.einsum("nki,nki->nk", X[:, None, :] - P[jj], nrm[pick[jj]])
            valid = np.isfinite(d) & (side >= -a.side_tol)
            ok = valid.any(1)
            first = jj[np.arange(len(X)), valid.argmax(1)]
            label[s:s + len(X)][ok] = m["cls"][pick[first[ok]]]
            instance[s:s + len(X)][ok] = m["inst"][pick[first[ok]]]
        ok = label >= 0
        scene = m["name"]
        dst = OUT / scene
        dst.mkdir(parents=True, exist_ok=True)
        np.savez(dst / f"{scene}.npz", coord=full[idx], color=rgb[idx], label=label, instance=instance, source_index=idx)
        counts = {c: int((label == i).sum()) for i, c in enumerate(names)}
        meta = {"scene": scene, "split": "test", "points": int(len(idx)), "labelled": int(ok.sum()),
                "undetermined (further than tol from the model)": int((~ok).sum()), "tol_m": a.tol,
                "extent": [round(float(v), 2) for v in np.ptp(full[idx], 0)], "point_counts": counts,
                "elements": m["elements"]}
        (dst / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        split["test"].append(scene)
        print(f"{scene}: {len(idx):,} points, {ok.mean():.0%} labelled; " +
              ", ".join(f"{c} {100 * v / max(len(idx), 1):.1f}%" for c, v in counts.items() if v) +
              f" ({time.time() - t0:.0f}s)", flush=True)
    (OUT / "split.json").write_text(json.dumps(split, indent=1))
    (HERE / "split.json").write_text(json.dumps(split, indent=1))
    report["building_points"] = {m["name"]: int((point_owner == k).sum()) for k, m in enumerate(models)}
    report["site_points_left_out"] = int((point_owner < 0).sum())
    (OUT / "alignment.json").write_text(json.dumps(report, indent=1))

    # plan-view check image
    r = 0.05
    img_lo = S[:, :2].min(0)
    W, H = (np.ptp(S[:, :2], 0) / r).astype(int) + 1
    img = np.full((H, W, 3), 255, np.uint8)
    ij = ((S[:, :2] - img_lo) / r).astype(int)
    img[H - 1 - ij[:, 1], ij[:, 0]] = (190, 190, 190)
    for m, (pts, pick, _) in zip(models, samples):
        q = apply(m["M"], pts)
        low = (q[:, 2] < g + 2.5) & np.isin(m["cls"][pick], [names.index("wall"), names.index("door_window")])
        d, _ = tree.query(q[low], workers=-1)
        ij = ((q[low, :2] - img_lo) / r).astype(int)
        ok = (ij >= 0).all(1) & (ij[:, 0] < W) & (ij[:, 1] < H)
        img[H - 1 - ij[ok, 1], ij[ok, 0]] = np.where((d[ok] < 0.10)[:, None], [20, 150, 50], [220, 30, 30]).astype(np.uint8)
    Image.fromarray(img).save(OUT / "alignment.png")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
