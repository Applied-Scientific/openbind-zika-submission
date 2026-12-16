#!/usr/bin/env bash
# Sequential single-GPU Dual-MLIP physics rescoring pipeline:
#   Step 1: Anti-drift OpenMM/AMBER14 + GBn2 pocket preparation & solvation (CPU)
#   Step 2: Orb-v3-conservative-omol tethered relaxation & single-point rescoring (PyTorch GPU/CPU)
#   Step 3: SO3LR tethered relaxation & single-point rescoring in fresh JAX chunks (JAX GPU/CPU)
#   Step 4: Aggregation with anti-artifact guards (vacuum explosion, GBn2 shift, proton transfer)
#
# Environment variables:
#   OPENMM_PYTHON      Python interpreter with OpenMM + OpenFF + PDBFixer + RDKit (default: python3)
#   ORBMOL_PYTHON      Python interpreter with orb-models + ASE + PyTorch         (default: python3)
#   SO3LR_PYTHON       Python interpreter with so3lr + JAX + ASE                  (default: python3)
#   MIN_FREE_VRAM_MIB  Minimum free VRAM when --gpu auto is used                  (default: 10000)
#   TMPDIR             Temporary directory                                        (default: /tmp)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

OPENMM_PYTHON="${OPENMM_PYTHON:-python3}"
ORBMOL_PYTHON="${ORBMOL_PYTHON:-python3}"
SO3LR_PYTHON="${SO3LR_PYTHON:-python3}"
MIN_FREE_VRAM_MIB="${MIN_FREE_VRAM_MIB:-10000}"

MANIFEST=""
OUT_DIR=""
GPU_SPEC="auto"
WORKERS="8"
CUTOFF="10.0"
RELAX_STEPS="40"
SO3LR_CHUNK_SIZE="16"
EXTRA_FLAGS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") --manifest PATH --out-dir DIR [options]

Options:
  --manifest PATH          Pairwise basin manifest JSON (required)
  --out-dir DIR            Output directory for prep/, openmm_gbn2/, orbmol/, so3lr/ (required)
  --gpu ID|auto|cpu        GPU index, 'auto' (pick GPU with most free VRAM), or 'cpu' (default: auto)
  --workers N              CPU workers for OpenMM prep/GBn2 (default: 8)
  --cutoff A               Pocket cutout radius in Angstroms (default: 10.0)
  --relax-steps N          Max tethered LBFGS steps per pose (default: 40)
  --so3lr-chunk-size N     Pairs per fresh JAX process for SO3LR (default: 16; 0 = single run)
  --overwrite              Recompute existing JSON outputs
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --manifest) MANIFEST="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --gpu) GPU_SPEC="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --cutoff) CUTOFF="$2"; shift 2 ;;
    --relax-steps) RELAX_STEPS="$2"; shift 2 ;;
    --so3lr-chunk-size) SO3LR_CHUNK_SIZE="$2"; shift 2 ;;
    --overwrite) EXTRA_FLAGS+=("--overwrite"); shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$MANIFEST" || -z "$OUT_DIR" ]]; then
  echo "ERROR: --manifest and --out-dir are required." >&2
  usage
  exit 2
fi

LOGS="$OUT_DIR/logs"
CHUNKS_DIR="$OUT_DIR/manifests_chunks"
mkdir -p "$OUT_DIR" "$LOGS" "$CHUNKS_DIR"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export TMPDIR="${TMPDIR:-/tmp}"
mkdir -p "$TMPDIR"

pick_gpu() {
  if [[ "$GPU_SPEC" != "auto" ]]; then
    echo "$GPU_SPEC 0"
    return 0
  fi
  local attempt best_gpu best_free
  for attempt in $(seq 1 20); do
    read -r best_gpu best_free < <(
      nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F',' '{gsub(/ /,""); print $1, $2}' \
        | sort -k2 -nr | head -n1
    )
    if [[ -n "${best_free:-}" && "$best_free" -ge "$MIN_FREE_VRAM_MIB" ]]; then
      echo "$best_gpu $best_free"
      return 0
    fi
    echo "[GPU-PICK] $(date -u +%H:%M:%SZ) Attempt $attempt/20: max free VRAM ${best_free:-0} MiB (<${MIN_FREE_VRAM_MIB} MiB). Waiting 60s..." >&2
    sleep 60
  done
  echo "[GPU-PICK] ERROR: No GPU reached >= ${MIN_FREE_VRAM_MIB} MiB free." >&2
  return 1
}

run_with_vram_monitor() {
  local tag="$1"
  local gpu_id="$2"
  local logfile="$3"
  local vramfile="$4"
  shift 4
  local t0
  t0=$(date +%s)
  "$@" > "$logfile" 2>&1 &
  local pid=$!
  local peak=0
  if [[ "$gpu_id" != "cpu" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    while kill -0 "$pid" 2>/dev/null; do
      local mem
      mem=$(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null \
        | awk -F',' -v p="$pid" '{gsub(/ /,""); if ($1==p) s+=$2} END{print s+0}')
      if [[ "${mem:-0}" -gt "$peak" ]]; then
        peak="$mem"
      fi
      sleep 1
    done
  fi
  wait "$pid"
  local rc=$?
  local t1
  t1=$(date +%s)
  printf '{"tag": "%s", "gpu": "%s", "peak_proc_vram_mib": %d, "wall_s": %d, "rc": %d}\n' \
    "$tag" "$gpu_id" "$peak" "$((t1 - t0))" "$rc" > "$vramfile"
  echo "[MONITOR] $(date -u +%H:%M:%SZ) $tag (gpu=$gpu_id) rc=$rc wall=$((t1 - t0))s peak_vram=${peak}MiB"
  return $rc
}

T_START=$(date +%s)
echo "================================================================================"
echo "[DUAL-MLIP] Start $(date -u +%Y-%m-%dT%H:%M:%SZ) | manifest=$MANIFEST"
echo "================================================================================"

echo "=== STEP 1/4: Anti-Drift OpenMM Prep + GBn2 Solvation (CPU, workers=$WORKERS) ==="
T_PREP0=$(date +%s)
CUDA_VISIBLE_DEVICES="" "$OPENMM_PYTHON" -m src.physics.prep_gbn2 \
  --manifest "$MANIFEST" \
  --out-dir "$OUT_DIR" \
  --workers "$WORKERS" \
  --cutoff "$CUTOFF" \
  "${EXTRA_FLAGS[@]}" \
  > "$LOGS/01_prep_gbn2.log" 2>&1
T_PREP1=$(date +%s)
N_PREP=$(find "$OUT_DIR/openmm_gbn2" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)
echo "[STEP 1 DONE] openmm_gbn2: $N_PREP JSONs in $((T_PREP1 - T_PREP0))s"

echo "=== STEP 2/4: Orb-v3-conservative-omol Rescoring ==="
read -r GPU_ORB FREE_ORB < <(pick_gpu)
echo "[STEP 2] Using gpu=$GPU_ORB (free=${FREE_ORB} MiB) for Orb-v3-omol"
T_ORB0=$(date +%s)
CUDA_ENV_ORB="$GPU_ORB"
[[ "$GPU_ORB" == "cpu" ]] && CUDA_ENV_ORB=""
run_with_vram_monitor "orbmol" "$GPU_ORB" "$LOGS/02_orbmol.log" "$LOGS/02_orbmol_vram.json" \
  env CUDA_VISIBLE_DEVICES="$CUDA_ENV_ORB" \
      OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$ORBMOL_PYTHON" -m src.physics.dual_mlip \
      --gpu "$GPU_ORB" \
      --engine orbmol \
      --manifest "$MANIFEST" \
      --out-dir "$OUT_DIR" \
      --relax-steps "$RELAX_STEPS" \
      "${EXTRA_FLAGS[@]}"
T_ORB1=$(date +%s)
N_ORB=$(find "$OUT_DIR/orbmol" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)
echo "[STEP 2 DONE] orbmol: $N_ORB JSONs in $((T_ORB1 - T_ORB0))s"

echo "=== STEP 3/4: SO3LR Rescoring (chunk_size=$SO3LR_CHUNK_SIZE, XLA_PYTHON_CLIENT_PREALLOCATE=false) ==="
T_SO30=$(date +%s)
"$OPENMM_PYTHON" - "$MANIFEST" "$CHUNKS_DIR" "$SO3LR_CHUNK_SIZE" <<'PYEOF'
import json, sys
from pathlib import Path

man_path, out_dir, csz = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
data = json.loads(man_path.read_text())
pairs = data["pairs"]
if csz <= 0 or csz >= len(pairs):
    chunks = [pairs]
else:
    chunks = [pairs[i : i + csz] for i in range(0, len(pairs), csz)]
for idx, ch in enumerate(chunks, 1):
    sub = dict(data)
    sub["pairs"] = ch
    (out_dir / f"so3lr_chunk{idx:03d}.json").write_text(json.dumps(sub, indent=2))
PYEOF

CHUNK_FILES=("$CHUNKS_DIR"/so3lr_chunk*.json)
N_CHUNKS=${#CHUNK_FILES[@]}
ci=0
for chunk_json in "${CHUNK_FILES[@]}"; do
  ci=$((ci + 1))
  read -r GPU_S FREE_S < <(pick_gpu)
  echo "[STEP 3.$ci/$N_CHUNKS] Using gpu=$GPU_S (free=${FREE_S} MiB) for $(basename "$chunk_json")"
  CUDA_ENV_SO3="$GPU_S"
  [[ "$GPU_S" == "cpu" ]] && CUDA_ENV_SO3=""
  run_with_vram_monitor "so3lr_chunk${ci}" "$GPU_S" "$LOGS/03_so3lr_chunk${ci}.log" "$LOGS/03_so3lr_chunk${ci}_vram.json" \
    env CUDA_VISIBLE_DEVICES="$CUDA_ENV_SO3" \
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
        XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
    "$SO3LR_PYTHON" -m src.physics.dual_mlip \
        --gpu "$GPU_S" \
        --engine so3lr \
        --manifest "$chunk_json" \
        --out-dir "$OUT_DIR" \
        --relax-steps "$RELAX_STEPS" \
        "${EXTRA_FLAGS[@]}"
done
T_SO31=$(date +%s)
N_SO3=$(find "$OUT_DIR/so3lr" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)
echo "[STEP 3 DONE] so3lr: $N_SO3 JSONs in $((T_SO31 - T_SO30))s"

echo "=== STEP 4/4: Aggregate Dual-MLIP Scores & Anti-Artifact Guards ==="
CUDA_VISIBLE_DEVICES="" "$OPENMM_PYTHON" -m src.physics.dual_mlip \
  --engine aggregate \
  --manifest "$MANIFEST" \
  --out-dir "$OUT_DIR" \
  > "$LOGS/04_aggregate.log" 2>&1

T_END=$(date +%s)
cat <<EOF > "$OUT_DIR/timing.json"
{
  "start_epoch": $T_START,
  "end_epoch": $T_END,
  "total_wall_s": $((T_END - T_START)),
  "prep_gbn2_wall_s": $((T_PREP1 - T_PREP0)),
  "orbmol_wall_s": $((T_ORB1 - T_ORB0)),
  "so3lr_wall_s": $((T_SO31 - T_SO30)),
  "n_openmm_gbn2": $N_PREP,
  "n_orbmol": $N_ORB,
  "n_so3lr": $N_SO3
}
EOF

echo "================================================================================"
echo "[DUAL-MLIP] ALL DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) total=$((T_END - T_START))s"
echo "================================================================================"
