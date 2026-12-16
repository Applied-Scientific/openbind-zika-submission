#!/usr/bin/env bash
# End-to-end 6-stage pipeline entrypoint for Zika NS2B-NS3 ligand docking and refinement.
# Stages: prep -> generate -> select -> physics -> refine -> verify
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

CONFIG="${ZIKA_CONFIG:-${REPO_ROOT}/config/paths.yaml}"
[[ -f "${CONFIG}" ]] || CONFIG="${REPO_ROOT}/config/paths.example.yaml"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/work}"
WORKERS="${WORKERS:-8}"

PYTHON="${PYTHON:-python3}"
PROTENIX_PYTHON="${PROTENIX_PYTHON:-${PYTHON}}"
BOLTZ2_PYTHON="${BOLTZ2_PYTHON:-${PYTHON}}"
OPENDDE_PYTHON="${OPENDDE_PYTHON:-${PYTHON}}"
ESMFOLD_PYTHON="${ESMFOLD_PYTHON:-${PYTHON}}"
OPENFOLD3_PYTHON="${OPENFOLD3_PYTHON:-${PYTHON}}"
OPENMM_PYTHON="${OPENMM_PYTHON:-${PYTHON}}"
ORBMOL_PYTHON="${ORBMOL_PYTHON:-${PYTHON}}"
SO3LR_PYTHON="${SO3LR_PYTHON:-${PYTHON}}"

# Optional flags: set BOLTZ2_LORA_CKPT to run Boltz-2 with a locally trained LoRA adapter,
# and RUN_OPENFOLD3=1 to include optional OpenFold3 candidate generation.
BOLTZ2_LORA_CKPT="${BOLTZ2_LORA_CKPT:-}"
RUN_OPENFOLD3="${RUN_OPENFOLD3:-0}"

STAGE="all"
DRY_RUN=0

usage() {
  echo "Usage: $(basename "$0") [--stage prep|generate|select|physics|refine|verify|all] [--config PATH] [--work-dir DIR] [--dry-run]"
  echo "Env overrides: PYTHON, PROTENIX_PYTHON, BOLTZ2_PYTHON, OPENDDE_PYTHON, ESMFOLD_PYTHON, OPENFOLD3_PYTHON, OPENMM_PYTHON, ORBMOL_PYTHON, SO3LR_PYTHON, BOLTZ2_LORA_CKPT, RUN_OPENFOLD3, ZIKA_CONFIG, WORK_DIR, WORKERS"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)    STAGE="$2"; shift 2 ;;
    --config)   CONFIG="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --dry-run)  DRY_RUN=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *)          echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

run_cmd() { echo "+ $*"; if [[ "${DRY_RUN}" -eq 0 ]]; then "$@"; fi; }

stage_prep() {
  echo "=== [1/6] PREP: Target inputs and crystal-MCS manifest ==="
  run_cmd "${PYTHON}" -m src.prep.prepare_inputs \
    --config "${CONFIG}" --out-dir "${WORK_DIR}/prep"
  run_cmd "${PYTHON}" -m src.prep.build_mcs_manifest \
    --config "${CONFIG}" --targets-manifest "${WORK_DIR}/prep/manifest.json" \
    --out-json "${WORK_DIR}/prep/mcs_manifest.json"
}

stage_generate() {
  echo "=== [2/6] GENERATE: Multi-family co-folding ensembles and pair caches ==="
  run_cmd "${PROTENIX_PYTHON}" -m src.generate.protenix \
    --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
    --mcs-manifest "${WORK_DIR}/prep/mcs_manifest.json" --out-dir "${WORK_DIR}/generate/protenix"
  run_cmd "${OPENDDE_PYTHON}" -m src.generate.opendde \
    --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
    --mcs-manifest "${WORK_DIR}/prep/mcs_manifest.json" --out-dir "${WORK_DIR}/generate/opendde"
  if [[ -n "${BOLTZ2_LORA_CKPT}" ]]; then
    run_cmd "${BOLTZ2_PYTHON}" -m src.generate.boltz2 \
      --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
      --ckpt-mode single_lora --lora-ckpt "${BOLTZ2_LORA_CKPT}" --out-dir "${WORK_DIR}/generate/boltz2"
  else
    run_cmd "${BOLTZ2_PYTHON}" -m src.generate.boltz2 \
      --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
      --ckpt-mode zero_shot --out-dir "${WORK_DIR}/generate/boltz2"
  fi
  run_cmd "${ESMFOLD_PYTHON}" -m src.generate.esmfold21 \
    --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
    --out-dir "${WORK_DIR}/generate/esmfold21"
  if [[ "${RUN_OPENFOLD3}" -eq 1 ]]; then
    run_cmd "${OPENFOLD3_PYTHON}" -m src.generate.openfold3 \
      --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
      --out-dir "${WORK_DIR}/generate/openfold3"
  fi
  run_cmd "${PROTENIX_PYTHON}" -m src.generate.extract_pair_cache \
    --model protenix --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
    --out-dir "${WORK_DIR}/generate/pair_cache/protenix"
  run_cmd "${BOLTZ2_PYTHON}" -m src.generate.extract_pair_cache \
    --model boltz2 --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
    --out-dir "${WORK_DIR}/generate/pair_cache/boltz2"
}

stage_select() {
  echo "=== [3/6] SELECT: Apo-frame clustering, medoid consensus, and Mode-U scoring ==="
  run_cmd "${PYTHON}" -m src.select.cluster_and_medoid \
    --config "${CONFIG}" --input-dir "${WORK_DIR}/generate/esmfold21" \
    --out-csv "${WORK_DIR}/select/basins.csv" --out-pkl "${WORK_DIR}/select/pose_cache.pkl" \
    --workers "${WORKERS}"
  run_cmd "${PYTHON}" -m src.select.build_unified_receptor \
    --config "${CONFIG}" --preset 8a15 --out-dir "${WORK_DIR}/select/unified_receptors"
  run_cmd "${OPENDDE_PYTHON}" -m src.select.mode_u_score \
    --backbone opendde --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
    --pose-cache "${WORK_DIR}/select/pose_cache.pkl" \
    --receptor-npz "${WORK_DIR}/select/unified_receptors/u_8a15.npz" \
    --out-csv "${WORK_DIR}/select/mode_u_opendde.csv"
  run_cmd "${PROTENIX_PYTHON}" -m src.select.mode_u_score \
    --backbone protenix --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
    --pose-cache "${WORK_DIR}/select/pose_cache.pkl" \
    --receptor-npz "${WORK_DIR}/select/unified_receptors/u_8a15.npz" \
    --out-csv "${WORK_DIR}/select/mode_u_protenix.csv"
  run_cmd "${ESMFOLD_PYTHON}" -m src.select.mode_u_score \
    --backbone esmfold21 --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
    --pose-cache "${WORK_DIR}/select/pose_cache.pkl" \
    --receptor-npz "${WORK_DIR}/select/unified_receptors/u_8a15.npz" \
    --out-csv "${WORK_DIR}/select/mode_u_esmfold21.csv"
}

stage_physics() {
  echo "=== [4/6] PHYSICS: Anti-drift OpenMM GBn2 prep and Dual-MLIP rescoring ==="
  run_cmd env \
    ZIKA_CONFIG="${CONFIG}" \
    OPENMM_PYTHON="${OPENMM_PYTHON}" \
    ORBMOL_PYTHON="${ORBMOL_PYTHON}" \
    SO3LR_PYTHON="${SO3LR_PYTHON}" \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    bash "${REPO_ROOT}/src/physics/run_dual_mlip.sh" \
      --manifest "${WORK_DIR}/select/discordant_pairs.json" \
      --out-dir "${WORK_DIR}/physics" \
      --workers "${WORKERS}"
}

stage_refine() {
  echo "=== [5/6] REFINE: Pair-map training, OpenDDE v2 SDEdit (fp32), and guards ==="
  if [[ ! -f "${WORK_DIR}/refine/pairmaps/best_protenix_to_opendde.pt" ]] || \
     [[ ! -f "${WORK_DIR}/refine/pairmaps/best_boltz2_to_opendde.pt" ]]; then
    run_cmd "${OPENDDE_PYTHON}" -m src.refine.train_pairmaps \
      --config "${CONFIG}" --source-model both \
      --opendde-cache-dir "${WORK_DIR}/generate/pair_cache/opendde" \
      --protenix-cache-dir "${WORK_DIR}/generate/pair_cache/protenix" \
      --boltz2-cache-dir "${WORK_DIR}/generate/pair_cache/boltz2" \
      --out-dir "${WORK_DIR}/refine/pairmaps"
  fi
  run_cmd "${OPENDDE_PYTHON}" -m src.refine.soupfold_sdedit \
    --config "${CONFIG}" --manifest "${WORK_DIR}/prep/manifest.json" \
    --mode sdedit --sigma 1.0 --k-samples 10 \
    --pair-cache-dir "${WORK_DIR}/generate/pair_cache" \
    --pairmaps-dir "${WORK_DIR}/refine/pairmaps" \
    --anchor-dir "${WORK_DIR}/select/staged_pdbs" --out-dir "${WORK_DIR}/refine/sdedit"
  run_cmd "${PYTHON}" -m src.refine.eval_sdedit_guards \
    --config "${CONFIG}" --refined-dir "${WORK_DIR}/refine/sdedit" \
    --anchor-dir "${WORK_DIR}/select/staged_pdbs" --out-dir "${WORK_DIR}/refine/guards" \
    --workers "${WORKERS}"
}

stage_verify() {
  echo "=== [6/6] VERIFY: 5-gate read-back validation and ZIP packaging ==="
  run_cmd "${PYTHON}" -m src.verify.verify_and_package \
    --config "${CONFIG}" --input-dir "${WORK_DIR}/select/staged_pdbs" \
    --swap-manifest "${WORK_DIR}/refine/guards/accepted_sdedit_swaps.json" \
    --out-zip "${WORK_DIR}/submission_400.zip" --report-dir "${WORK_DIR}/verify_report" \
    --workers "${WORKERS}"
}

case "${STAGE}" in
  prep)     stage_prep ;;
  generate) stage_generate ;;
  select)   stage_select ;;
  physics)  stage_physics ;;
  refine)   stage_refine ;;
  verify)   stage_verify ;;
  all)      stage_prep; stage_generate; stage_select; stage_physics; stage_refine; stage_verify ;;
  *)        echo "Unknown stage: ${STAGE}" >&2; usage; exit 2 ;;
esac
