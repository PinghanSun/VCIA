# VCIA experiments

VCIA selects which peers can replace their stored clustering models in each training round. These experiments evaluate federated graph clustering on PROTEINS, ENZYMES, IMDB-BINARY, MUTAG and NCI1.

| `STUDY` in [run.py](run.py) | Experiment |
| --- | --- |
| `ranking` | Compare VCIA, J-Rank-Feasible and No-Verify across training rounds. |
| `extension` | Test additional data splits when the two rankers exchange the lead on NMI or ARI. |
| `ablation` | Measure how drift limits, reassignment limits, update counts and model age affect selection. |
| `composition` | Compare constrained and unconstrained selections on the same model snapshots. |
| `replay` | Compare ranking rules on shared snapshots using the same audit samples. |
| `trajectory` | Track ACC, NMI, ARI and macro F1 after each training round. |
| `sensitivity` | Vary the partition parameter, audit size, candidate budget, reassignment threshold and local epochs one at a time. |
| `pilot` | Compare VCIA with and without peer screening on an inner validation split. |
| `timing` | Measure screening costs in paired runs that alternate execution order. |
| `budget` | Measure how the number of audit samples affects model replacements. |
| `nci1` | Compare sampled audits with full evaluation of the NCI1 probe pool. |
| `mmfd` | Compare selection policies using scalar minimum mean factorization distance (MMFD) features. |
| `spectral` | Compare scalar MMFD features with their spectral embedding. |
| `topology` | Compare graph topology features with a kernel embedding that also uses Weisfeiler–Lehman features. |
| `role` | Compare structural role embeddings with Gaussian mixture membership probabilities. |

The experiments use Python 3.13 or later with NumPy, SciPy, scikit-learn and threadpoolctl.
