#!/usr/bin/env bash
# Segment point clouds and meshes. Usage:
#   methods/sam3_multiview/segment.sh my_scan.las            one file
#   methods/sam3_multiview/segment.sh my_folder/             every .ply .las .laz .e57 .txt .obj .glb .fbx in a folder
# Results go to methods/sam3_multiview/results/<name>_<classes>/
# Extra options are passed through, e.g.  ./segment.sh facade.obj --up y
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CONDA=$(command -v mamba || command -v conda)
IN="$1"; shift

run_one() {
  name=$(basename "${1%.*}")
  echo "=== $name ==="
  $CONDA run -n heritage-sam3 --no-capture-output \
    python "$HERE/segment.py" "$1" --save-views "${@:2}"
}

if [ -d "$IN" ]; then
  find "$IN" -maxdepth 1 -type f \( -iname '*.ply' -o -iname '*.las' -o -iname '*.laz' \
       -o -iname '*.e57' -o -iname '*.txt' -o -iname '*.obj' -o -iname '*.glb' -o -iname '*.fbx' \) -print0 | sort -z |
  while IFS= read -r -d '' f; do run_one "$f" "$@"; done
else
  run_one "$IN" "$@"
fi
echo "Done. Results are in methods/sam3_multiview/results/."
