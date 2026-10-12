#!/usr/bin/env bash
# SAM 3 multi-view on meshes (.obj .glb .gltf .ply .fbx). Usage:
#   mesh/methods/sam3_multiview/segment.sh data/raw/building.fbx       one file
#   mesh/methods/sam3_multiview/segment.sh my_folder/       every .obj .glb .gltf .fbx .ply in a folder
# Results go to mesh/methods/sam3_multiview/results/<name>_<classes>/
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
  find "$IN" -maxdepth 1 -type f \( -iname '*.obj' -o -iname '*.glb' -o -iname '*.gltf' -o -iname '*.fbx' -o -iname '*.ply' \) -print0 | sort -z |
  while IFS= read -r -d '' f; do run_one "$f" "$@"; done
else
  run_one "$IN" "$@"
fi
echo "Done. Results are in mesh/methods/sam3_multiview/results/."
