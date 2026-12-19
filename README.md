# When Does Test-Time Memory Forget?

Code for our COMS 6998 (Continual Learning and Memory Models, Fall 2026) project.
We test Titans, a fast/slow multi-timescale Titans variant (a simplified stand-in for HOPE), and DeltaNet
on a synthetic associative-recall task whose input changes in one controlled way at a time
(covariate, label, domain and conflict shift), with all weights frozen after training.

Team: Yuanyi (Leo) Liu, Jiawen Lyu, Chenjishi Lin, Haoyang Li.

## Files

| File | What it does |
|---|---|
| `data.py` | Training batches (plain recall, no shift) and test streams with each shift type and pattern |
| `models.py` | Shared backbone with a swappable memory layer: `titans`, `fastslow`, `deltanet`, plus the Titans ablation variants |
| `train_eval.py` | Trains one model with the curriculum, then evaluates every shift on 48-pair streams (accuracy matrix, forgetting, plasticity, overwrite / stale / other) |
| `eval_long.py` | Re-evaluates saved models on 96-pair streams |
| `plot.py` | Plots and `summary.csv` from a results folder |
| `run_all.sh` | All three models x seeds 0, 1, 2 from the command line, then plots |
| `random_tokens/` | Versions of `data.py`, `train_eval.py`, `eval_long.py` that map every token to a random id in a 10,000-token vocabulary, drawn per seed |
| `notebooks/` | The Colab notebooks we ran (T4 GPU). Each one writes the code files it needs, so it runs on its own |
| `results/` | Per-seed evaluation files and summary tables behind every number in the report |
| `report_figures/` | Scripts for the report figures |

## Reproducing the results

All runs used a Colab T4 GPU, `titans-pytorch==0.6.0` and `flash-linear-attention==0.6.1`.
Each notebook: Runtime > Change runtime type > T4 GPU, then Run all. Results are saved to Google Drive.

| Notebook | Runs | Report |
|---|---|---|
| `run_colab_main.ipynb` | Titans, fast/slow Titans, DeltaNet; 3 seeds; all shifts, 48 and 96 pairs | Figures 3-4, Table 3 |
| `run_colab_ablation_round1.ipynb` | Titans with a linear memory, no momentum, and both | Table 1, Figure 5 |
| `run_colab_ablation_round2.ipynb` | Titans with normalized keys and a 10x step-size cap | Table 1, Figure 5 |
| `run_colab_random_tokens.ipynb` | All three models with random token ids | Appendix, Table 2 |

Single run from the command line (GPU needed for DeltaNet):

```bash
pip install titans-pytorch==0.6.0 flash-linear-attention==0.6.1 matplotlib pandas
python train_eval.py --memory titans --seed 0 --steps 2000 --out results
python eval_long.py --src results --out results_long
python plot.py results
```

`--memory` takes `titans`, `fastslow`, `deltanet`, or an ablation variant:
`titans_linear`, `titans_nomom`, `titans_linear_nomom`, `titans_linear_nomom_qknorm`,
`titans_linear_nomom_lr10`, `titans_qknorm`. With no ablation option set, `models.py` builds exactly the
models of the main runs (same parameter counts).

Report figures: `cd report_figures && python make_result_figs.py && python make_overview.py && python make_scatter.py`.
