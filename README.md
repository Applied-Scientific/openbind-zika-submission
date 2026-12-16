# OpenBind Blind Challenge 1: Zika NS2B-NS3 Protease

Code and public inputs for our final submission (`avocado-toast`) to OpenBind Blind Challenge 1, predicting 3D bound complexes for 400 blinded ligands against Zika virus NS2B-NS3 protease.

On the public leaderboard (200 compounds), this pipeline scores 158/200 passing (79.0%), 200/200 PoseBusters valid, mean BiSyRMSD 1.379 A, LDDT-PLI 0.874, and LDDT-LP 0.983. All inputs, templates, and pretrained weights are public.

## Structure

```text
config/
  paths.example.yaml        Template for checkpoint and Python environment paths
  closed_templates.txt      117 public pre-cutoff closed-conformation Zika PDB IDs
data/
  inputs/                   Challenge SMILES CSV, 214-aa construct FASTA, 29HN apo structure
  msa/                      Shared NS2B-NS3 alignments for Protenix, OpenDDE, and Boltz-2
  submission/               400-target manifest and 5-gate verification receipt
src/
  common/                   Config loader, apo-frame alignment, geometry projection, template/LoRA helpers
  prep/                     Input preparation and multi-donor MCS manifest builder
  generate/                 Protenix, OpenDDE v2, Boltz-2 (+ LoRA trainer), ESMFold2.1, OpenFold3, pair-cache extraction
  select/                   Symmetry-aware RMSD clustering, unified receptor builder, and Mode-U scoring
  physics/                  OpenMM AMBER14/GBn2 prep and matched-receptor Orb-v3-omol / SO3LR rescoring
  refine/                   Pair-map MLP trainer, pair-blended low-noise SDEdit, and acceptance guards
  verify/                   5-gate validation (format, bond orders, PoseBusters, stereo, clashes) and ZIP packager
scripts/
  run_pipeline.sh           End-to-end stage runner
docs/
  METHOD_REPORT.md          Short methodology write-up
```

## How the pipeline works

1. Prepare inputs (`src/prep`): validate the 214-aa NS2B-NS3 sequence, build blind RDKit conformers from the raw challenge SMILES, strip ligands from closed-conformation Zika crystal templates, and compute ring-complete MCS mappings for analog conditioning.
2. Generate candidates (`src/generate`): run Protenix, OpenDDE v2, Boltz-2, and ESMFold2.1 (plus optional Boltz-2 LoRA and OpenFold3) with closed-conformation templates and stereochemistry/ring-planarity projection (`src/common/proj2610.py`), and cache Protenix and Boltz-2 pair representations.
3. Cluster and score (`src/select`): align every complex onto the `29HN` apo pocket frame, cluster poses by symmetry-aware heavy-atom RMSD, pick consensus medoids, and score discordant targets on a shared receptor across backbones (`mode_u_score.py`).
4. Rescore discordant drug pairs (`src/physics`): relax hydrogens once in OpenMM (AMBER14 + GBn2) with matched `B:TRP50` rotamers, then rescore competing binding modes with Orb-v3-omol and SO3LR.
5. Refine (`src/refine`): train the two lightweight pair-map projection MLPs (`train_pairmaps.py`), run low-noise (`sigma = 1.0` or `1.5 A`) pair-blended OpenDDE v2 SDEdit (`40% OpenDDE / 30% Protenix / 30% Boltz-2`), and keep updates only when they pass drift, rotamer, contact, and clash guards.
6. Verify and package (`src/verify`): check all 400 complexes for chain format, ligand bond orders, PoseBusters docking checks, 3D InChI/CIP stereochemistry, and minimum interatomic distance, then write and read-back verify the submission archive.

## Model artifacts

Model weights are not tracked in git. They fall into two groups:

- Upstream pretrained checkpoints: download directly from the upstream repositories listed below and set their paths in `config/paths.yaml`.
- Locally trained artifacts: reproduced from public structures using scripts in this repo. `src/refine/train_pairmaps.py` trains the two 5.72M-parameter self-supervised pair-map MLPs (`best_protenix_to_opendde.pt` and `best_boltz2_to_opendde.pt`) required by `soupfold_sdedit.py`. `src/generate/train_boltz2_lora.py` trains the optional Boltz-2 diffusion LoRA adapter (used for 5/400 pre-refinement anchors and 2/400 direct outputs; pass `BOLTZ2_LORA_CKPT=...` to enable). `src/generate/openfold3.py` is also optional (1/400 pre-refinement anchor, 0/400 direct outputs; set `RUN_OPENFOLD3=1` to include).

## Setup and usage

Copy the path template and fill in your local checkpoint and environment locations:

```bash
cp config/paths.example.yaml config/paths.yaml
```

The core selection, preparation, and verification scripts need Python 3.10+ with `numpy`, `pandas`, `scipy`, `pyyaml`, `gemmi`, `rdkit`, and `posebusters`. Each external model runs in its own Python environment configured in `config/paths.yaml`.

Preview the pipeline commands without running them:

```bash
bash scripts/run_pipeline.sh --config config/paths.yaml --stage all --dry-run
```

Run a single stage (`prep`, `generate`, `select`, `physics`, `refine`, or `verify`):

```bash
bash scripts/run_pipeline.sh --config config/paths.yaml --stage verify
```

Every module under `src/` also runs directly with `python -m src.<package>.<module> --help`.

Note on cache files: intermediate pose caches and pair-representation files use Python `pickle` and PyTorch `.pt` serialization. Only load cache files that you generated locally or trust.

## External models

| Component | Upstream source | License | Role |
|---|---|---|---|
| Protenix (`protenix_base_20250630_v1.0.0.pt`) | https://github.com/bytedance/Protenix | Apache-2.0 | Primary co-folder, pair donor, Mode-U scorer |
| OpenDDE v2 (`opendde_v2.pt`) | https://github.com/aurekaresearch/OpenDDE | Code: Apache-2.0; weights: [OpenDDE-v2 Community License](https://github.com/aurekaresearch/OpenDDE/blob/main/README.md#license) | Co-folder, pair-blended SDEdit backbone, Mode-U scorer |
| Boltz-2 (`boltz2_conf.ckpt`) | https://github.com/jwohlwend/boltz | MIT | Co-folder, optional LoRA adapter, pair donor |
| ESMFold2.1 (`biohub/ESMFold2.1-Cutoff2025`) | https://huggingface.co/biohub/ESMFold2.1-Cutoff2025 | MIT | Orthogonal co-folder and Mode-U scorer |
| OpenFold3 (`of3-ob-2025-06-30-174k.pt`) | https://openfold.io/ | Apache-2.0 | Optional co-folder (1/400 pre-refinement anchor) |
| Orb-v3-omol (`orb_v3_conservative_omol`) | https://github.com/orbital-materials/orb-models | Apache-2.0 | Matched-receptor energy rescoring |
| SO3LR | https://github.com/general-molecular-simulations/so3lr | MIT | Second independent MLIP for matched-receptor rescoring |
| OpenMM + AMBER14 / GBn2 | https://github.com/openmm/openmm | MIT / LGPL | Hydrogen relaxation and implicit solvation |

## Method report and submission metadata

See [docs/METHOD_REPORT.md](docs/METHOD_REPORT.md) for the methodology summary and validation protocol. The final 400-compound manifest and 5-gate verification summary are in `data/submission/`.

## License

Pipeline code in this repository is licensed under Apache-2.0 (`Copyright 2026 Rhizome Research`, see [LICENSE](LICENSE)). External pretrained weights are not included and remain under their respective upstream licenses. In particular, `opendde_v2.pt` is governed by the [OpenDDE-v2 Community License](https://github.com/aurekaresearch/OpenDDE/blob/main/README.md#license), which permits research and drug-discovery uses with separate terms and restrictions for hosted inference services.
