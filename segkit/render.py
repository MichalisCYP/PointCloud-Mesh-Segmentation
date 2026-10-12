"""Virtual cameras and a z-buffered GPU point-splatting renderer."""
import math

import numpy as np
import torch
from scipy.spatial import cKDTree


def to_z_up(xyz, up):
    """Rendering assumes Z-up; convert Y-up data (common in photogrammetry exports)."""
    return np.stack([xyz[:, 0], -xyz[:, 2], xyz[:, 1]], 1) if up == "y" else xyz


def point_spacing(xyz, n_probe=20000):
    """Median nearest-neighbour distance (numpy (N,3))."""
    probe = xyz[np.random.default_rng(0).choice(len(xyz), min(n_probe, len(xyz)), replace=False)]
    return float(np.median(cKDTree(xyz).query(probe, k=2)[0][:, 1]))


def look_at(eye, target, up=(0, 0, 1)):
    f = target - eye
    f = f / np.linalg.norm(f)
    up = np.asarray(up, float)
    if abs(f @ up) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return eye, np.stack([r, u, f])  # rows: right, up, forward


ORBIT_ELEVATIONS = (5, 25, 50)


def make_cameras(xyz, mode="orbit", fov_deg=50.0, n_azimuth=12, eye_height=1.7, zoom=1.0,
                 elevations=ORBIT_ELEVATIONS):
    """Cameras as (eye, R, fov). 'orbit' rings around the data, 'inside' looks around from the centre."""
    lo, hi = np.percentile(xyz, 1, 0), np.percentile(xyz, 99, 0)
    center = (lo + hi) / 2
    cams = []
    if mode in ("orbit", "both"):
        fov = math.radians(fov_deg)
        radius = 0.5 * np.linalg.norm(hi - lo) / math.sin(fov / 2) * 1.05 / zoom
        for elev in elevations:
            for k in range(n_azimuth):
                a, e = 2 * math.pi * k / n_azimuth, math.radians(elev)
                eye = center + radius * np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
                cams.append((*look_at(eye, center), fov_deg))
    if mode in ("inside", "both"):
        eye = np.array([center[0], center[1], lo[2] + eye_height])
        for pitch in (0, 35, 70):
            for k in range(n_azimuth):
                a, p = 2 * math.pi * k / n_azimuth, math.radians(pitch)
                d = np.array([math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), math.sin(p)])
                cams.append((*look_at(eye, eye + d), 90.0))
        cams.append((*look_at(eye, eye + np.array([0, 0, 1.0])), 90.0))  # straight up
    return cams


@torch.no_grad()
def render(xyz, rgb, cam, size, spacing, max_splat=6, bg=255):
    """Render torch points. Returns image (H,W,3) uint8 numpy and index map (H,W) torch (-1 = empty).

    Each point is a square splat sized to the projected point spacing, so surfaces
    render closed; the index map holds the front-most point per pixel (z-buffer).
    """
    eye, R, fov_deg = cam
    W = H = size
    dev = xyz.device
    rel = (xyz - torch.as_tensor(eye, device=dev, dtype=xyz.dtype)) @ torch.as_tensor(R.T, device=dev, dtype=xyz.dtype)
    z = rel[:, 2]
    focal = (W / 2) / math.tan(math.radians(fov_deg) / 2)
    vis = z > 0.05
    idx = torch.nonzero(vis).squeeze(1)
    z = z[vis]
    px = (focal * rel[vis, 0] / z + W / 2).round().long()
    py = (-focal * rel[vis, 1] / z + H / 2).round().long()
    rad = (focal * spacing / z / 2).ceil().clamp(0, max_splat).long()

    zbuf = torch.full((H * W,), float("inf"), device=dev, dtype=z.dtype)
    offsets = [(dx, dy) for dx in range(-max_splat, max_splat + 1) for dy in range(-max_splat, max_splat + 1)]
    for pass_ in (0, 1):
        idmap = torch.full((H * W,), -1, device=dev, dtype=torch.long)
        for dx, dy in offsets:
            m = rad >= max(abs(dx), abs(dy))
            x, y = px + dx, py + dy
            m &= (x >= 0) & (x < W) & (y >= 0) & (y < H)
            pix = (y * W + x)[m]
            if pass_ == 0:
                zbuf.scatter_reduce_(0, pix, z[m], reduce="amin")
            else:
                front = z[m] <= zbuf[pix] * 1.002
                idmap[pix[front]] = idx[m][front]
    img = torch.full((H * W, 3), bg, device=dev, dtype=torch.uint8)
    hit = idmap >= 0
    img[hit] = rgb[idmap[hit]]
    return img.view(H, W, 3).cpu().numpy(), idmap.view(H, W)
