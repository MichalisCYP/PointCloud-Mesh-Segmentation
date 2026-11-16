# SAM 3 multi-view: point clouds

How the method works, all options and limitations: [`segkit/methods/sam3_multiview.md`](../../../segkit/methods/sam3_multiview.md).

```bat
pointcloud\methods\sam3_multiview\segment.bat data\raw\scans\AgiosSavvas.e57 --classes annfass --zoom 1.8
```

Point cloud specifics: up to `--max-points` (default 6 M) points are rendered; the rest copy their
nearest labelled neighbour. Check framing first with `--render-only` and use `--zoom` when the
building is small in the frame. Exteriors: `--views orbit`; a single interior: `--views inside`.

`results/<input>_<classes>/` holds each run.
