# data/

Inputs live here (this folder's contents are git-ignored, except this README). Layout:

```
data/
  raw/                original files as received
    annfass/          ANNFASS benchmark: FBX meshes, spreadsheets, reference photos
    ArCH/             ArCH benchmark: Training/ and Test/ scenes (.txt); logs/ = download logs
    scans/            our own point clouds (.e57 .las .ply ...), e.g. AgiosSavvas.e57,
                      51_030413_3235_Paphos_56_7_local_1Cm_merged.e57
    meshes/           our own meshes (.fbx .obj .glb ...), e.g. StavrosMisirikou.fbx
    ifc/              BIM models (.ifc) that go with our scans, named like the scans
                      (e.g. 51_030413_3235_Paphos_55.ifc)
  ground_truth/       prepared evaluation data per benchmark (built by <mesh|pointcloud>/datasets/<name>/prepare.py)
  archives/           original downloads (zips)
```

Files can also stay anywhere else; every script takes a path. Method-specific prepared data
(e.g. Pointcept format, fine-tuning pools) lives in `<mesh|pointcloud>/methods/<method>/data/` instead.
FBX inputs get a cached `<name>.converted.glb` written next to them (git-ignored).
