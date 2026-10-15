# data/

Put input scans and meshes here (this folder's contents are git-ignored). Suggested layout:

```
data/
  raw/            original files as received (.e57 .las .ply .fbx .obj ...); raw/annfass/, raw/ArCH/ for benchmarks
  ground_truth/   prepared evaluation data per benchmark (built by <mesh|pointcloud>/datasets/<name>/prepare.py)
  archives/       original downloads (zips)
```

Files can also stay anywhere else; every script takes a path. Method-specific prepared data
(e.g. Pointcept format) lives in `<mesh|pointcloud>/methods/<method>/data/` instead.
FBX inputs get a cached `<name>.converted.glb` written next to them (git-ignored).
