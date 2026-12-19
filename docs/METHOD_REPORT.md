# OpenBind Blind Challenge 1: Zika virus NS2B-NS3 protease

Methodology Report  
Structure prediction (400 compounds) | Team `avocado-toast` | Public data only

## Description of the approach

Our submission predicts one bound 3D complex for each of the 400 blinded ligands. We combine several open-weight biomolecular co-folding models with closed-conformation Zika NS2B-NS3 templates, consensus pose clustering, matched-receptor physics rescoring, and conservative low-noise diffusion refinement.

Drug-like ligands (18 or more heavy atoms) and smaller fragments (fewer than 18 heavy atoms) behave differently in the NS2B-NS3 active site. Larger ligands usually share conserved binding cores with occasional solvent-exposed tail flips, whereas fragments show higher orientational degeneracy across subpockets. Separating consensus selection from energy-based tie-breaking on discordant targets handles both regimes while keeping valid ligand chemistry and stereochemistry on every output structure.

### Models

We generate candidate complexes with publicly released pretrained co-folding models, primarily Protenix, OpenDDE v2, Boltz-2, and ESMFold2.1, supplemented by OpenFold3 and lightweight Boltz-2 adaptation on public structures. The models predict the canonical two-chain NS2B-NS3 construct directly from the raw challenge SMILES and shared multiple sequence alignments, with geometry projection during sampling to maintain chirality and ring planarity.

For structural conditioning, we supply closed-conformation public Zika NS2B-NS3 templates alongside the challenge apo structure (`29HN`) and exclude inactive open-NS2B conformations. Public Zika NS2B-NS3 crystal structures include both active closed-NS2B and inactive open-NS2B states; conditioning strictly on closed templates keeps the catalytic cleft in the bound-like geometry observed in orthosteric complexes.

Single co-folding models systematically miss different subsets of ligands and occasionally converge on confident wrong orientations. To combine orthogonal structural priors inside a single consistent diffusion pass, we blend pair representations across Protenix, OpenDDE v2, and Boltz-2. We use this fused pass both for de novo generation and for conservative low-noise diffusion refinement. Most final complexes receive a light refinement pass around the selected binding mode to tighten pocket packing and contact geometry without jumping out of that mode.

To pick one complex per target, we align candidate structures onto a common apo pocket backbone frame and cluster ligands by symmetry-aware heavy-atom RMSD. Within-family and cross-family medoid consensus selects the primary binding mode when models agree. When co-folding families disagree on drug-like targets, we combine cross-backbone structural likelihood agreement with matched-receptor physics rescoring using two independent machine-learned interatomic potentials (Orb-v3-omol and SO3LR) plus OpenMM/AMBER14 implicit-solvent relaxation. Raw force-field or learned-potential energies are noisy when comparing poses placed in slightly different co-folded protein coordinates, so evaluating competing ligand basins on matched receptor coordinates isolates ligand-pocket interaction quality from protein-backbone noise.

### Data and templates

We used only public data and publicly released pretrained model checkpoints, with no large-scale pretraining of our own. Inputs are the challenge NS2B-NS3 protein sequences, the 400 blinded ligand SMILES, the challenge apo structure (`29HN`), public multiple sequence alignments, and public RCSB PDB Zika NS2B-NS3 crystal structures released before the model cutoffs for closed-conformation templating and close-analog conditioning. All ligands use the raw challenge SMILES representation.

### Validation and quality control

Many public Zika structures predate newer co-folding checkpoints, which can inflate naive local accuracy estimates. We evaluated methods locally only on held-out public Zika NS2B-NS3 crystal structures released after each checkpoint's training cutoff, grouped splits by chemical series, and scored under the exact challenge criteria (`BiSyRMSD < 1.50 A`, `LDDT-PLI > 0.80`, and PoseBusters validity) with series-grouped confidence intervals. This protocol prevented overfitting to memorized chemical series and caught several ideas that looked good on unguarded metrics but failed out of series. Because series-disjoint validation is stricter than close-analog blind targets, we accepted or rejected every modeling change on these leak-free local benchmarks before checking aggregate live leaderboard metrics.

Before submission, we check all 400 final complexes against the challenge validator, PoseBusters docking checks, molecular identity, and 3D stereochemical parity (400/400 pass).

## Performance comments

Combining multiple co-folding families with closed-conformation Zika templates outperformed any single generator in both local validation and live scoring. On the [final OpenBind leaderboard](https://openbind.uk/news/wrapping-up-the-first-openbind-blind-challenge-the-final-zika-ns2b-ns3-leaderboard/), `avocado-toast` came in second with a success rate of **320 / 400 (80.00%)**. Protenix and OpenDDE v2 give the strongest core coverage, while Boltz-2 and ESMFold2.1 add orthogonal signal for catching mode disagreements and alternative orientations. Conservative low-noise diffusion refinement consistently improved continuous RMSD and contact metrics without disturbing well-supported binding modes.

Across local benchmarks, pose selection remains the main bottleneck: a passing binding mode is often already in the multi-family candidate pool even when consensus or confidence scores pick another basin. Small fragments and larger drug-like ligands with flexible solvent-exposed tails are still the hardest cases, often sitting near the `1.50 A` RMSD boundary despite high protein-ligand contact accuracy.

## Availability

All underlying co-folding models, machine-learned potentials, and structure utilities are publicly available open-source or open-weight tools. This repository provides the pipeline code used to produce our submission. No proprietary data were used.
