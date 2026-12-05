#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
CONFIG="${1:-${REPO_ROOT}/configs/intergen_3p.yaml}"
MODE="${2:-all}"
if [[ "${MODE}" != "all" && "${MODE}" != "motion" ]]; then
  echo "Usage: $0 [CONFIG] [all|motion]" >&2
  exit 2
fi
CONFIG="$(realpath "${CONFIG}")"
cd "${REPO_ROOT}"
PROGRESS=()
if [[ "${NO_PROGRESS:-0}" == "1" ]]; then PROGRESS+=(--no-progress); fi
OVERWRITE=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then OVERWRITE+=(--overwrite); fi

"${PYTHON_BIN}" -m pair2scene generate --config "${CONFIG}" --device "${DEVICE}" "${PROGRESS[@]}" "${OVERWRITE[@]}"
OUTPUT_DIR="$("${PYTHON_BIN}" -c 'import sys; from pair2scene.config import load_config, resolve_path; print(resolve_path(load_config(sys.argv[1])["OUTPUT_DIR"]))' "${CONFIG}")"
NUM_SAMPLES="$("${PYTHON_BIN}" -c 'import sys; from pair2scene.config import load_config; print(load_config(sys.argv[1])["SAMPLING"]["NUM_SAMPLES"])' "${CONFIG}")"
for ((index = 0; index < NUM_SAMPLES; index++)); do
  printf -v SAMPLE '%s/sample_%03d' "${OUTPUT_DIR}" "${index}"
  "${PYTHON_BIN}" -m pair2scene animate "${SAMPLE}/motion.npz" --output "${SAMPLE}/joints.mp4" "${OVERWRITE[@]}"
  if [[ "${MODE}" == "all" ]]; then
    "${PYTHON_BIN}" -m pair2scene fit "${SAMPLE}/motion.npz" --output "${SAMPLE}/smplh_params.npz" --device "${DEVICE}" "${PROGRESS[@]}" "${OVERWRITE[@]}"
    "${PYTHON_BIN}" -m pair2scene export "${SAMPLE}/smplh_params.npz" --output "${SAMPLE}/smplh_meshes.npz" --device "${DEVICE}" "${PROGRESS[@]}" "${OVERWRITE[@]}"
    "${PYTHON_BIN}" -m pair2scene render "${SAMPLE}/smplh_meshes.npz" --output "${SAMPLE}/smplh.mp4" "${OVERWRITE[@]}"
  fi
done
