#!/usr/bin/env bash
# SAM 3 multi-view on point clouds (.e57 .las .laz .ply .txt). Usage:
#   pointcloud/methods/sam3_multiview/segment.sh data/raw/scan.e57       one file
#   pointcloud/methods/sam3_multiview/segment.sh my_folder/       every .e57 .las .laz .ply .txt in a folder
# Results go to pointcloud/methods/sam3_multiview/results/<name>_<classes>/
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
  find "$IN" -maxdepth 1 -type f \( -iname '*.e57' -o -iname '*.las' -o -iname '*.laz' -o -iname '*.ply' -o -iname '*.txt' \) -print0 | sort -z |
  while IFS= read -r -d '' f; do run_one "$f" "$@"; done
else
  run_one "$IN" "$@"
fi
echo "Done. Results are in pointcloud/methods/sam3_multiview/results/."
