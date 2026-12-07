# Forgetting in Test-Time Memory: Titans vs. Nested Learning Under Distribution Shift

COMS 6998 Continual Learning and Memory Models, Fall 2026.
Leo Liu, Jiawen Lyu, Chenjishi Lin, Haoyang Li.

We train small memory models on plain associative recall, freeze their weights, then feed
them streams whose distribution changes between phases. All forgetting happens inside the
test-time memory. We compare Titans with a simplified multi-timescale Titans (fast + slow
memory, our stand-in for HOPE's Continuum Memory System) and DeltaNet.

## Files

| File | What it does |
|---|---|
| `data.py` | Synthetic MQAR data. Training batches (no shift) and test streams with 5 shift types (`none`, `covariate`, `label`, `domain`, `conflict`) x 2 patterns (`abrupt`, `gradual`) |
| `models.py` | Shared backbone + swappable memory layer: `titans`, `fastslow`, `deltanet` |
| `train_eval.py` | Trains one model on unshifted data, saves it, evaluates every shift setting |
| `eval_long.py` | Re-evaluates saved models on longer streams (4 phases x 24 pairs = 96 pairs, twice the training length) so the memory is under capacity pressure; writes `results_long/` |
| `plot.py` | Summary table over seeds + plots (`python plot.py results_long` for the long streams) |
| `run_all.sh` | All models x seeds 0,1,2, then plots |
| `run_colab.ipynb` | The same, as one Colab notebook (Runtime > Run all) |

## Quick start (GPU recommended)

```bash
pip install titans-pytorch matplotlib
pip install flash-linear-attention        # only for DeltaNet, needs a CUDA GPU
python train_eval.py --memory titans --seed 0      # one run
bash run_all.sh                                    # everything
```

Training prints recall accuracy every 100 steps. **Check it gets high (90%+) before trusting
the shift results.** If it does not, raise `--steps` or lower `--lr`.

## Outputs (in `results/`)

- `<model>_seed<k>_eval.json`: for each `shift/pattern`, the accuracy matrix `R`
  (`R[i][j]` = accuracy on phase j's keys, queried right after phase i), `forgetting`,
  `plasticity`, `final_avg_acc`, `phase_A_final_acc`
- `summary.csv`: mean and std over seeds
- `forgetting.png`, `plasticity.png`, `R_<model>_<shift>_abrupt.png`, `training_curves.png`

## Metrics

- **Forgetting**: for each earlier phase, best accuracy it ever had minus its accuracy at the
  end of the stream, averaged over phases.
- **Plasticity**: accuracy on each phase right after reading it.
- The `none` shift is the control: some forgetting comes just from storing more pairs.
  Compare each shift against `none` to see the effect of the shift itself.
- For `conflict`, the correct answer is a key's latest value, so dropping the old value is the
  desired behavior.

## Notes

- Titans layers have a short causal convolution before the memory (as in the Titans paper).
  Without it the memory cannot link a key token with the value token after it, and the model
  stays at chance.
- Training uses an adaptive curriculum: 8 pairs until running accuracy passes 90%, then 16,
  32, then a mix of all lengths up to 48. Trained on 48 pairs from the start, the model stays
  at chance.
- Batch size shrinks for longer sequences (`--token_budget`, default 2400 tokens). Titans'
  memory is GPU-memory hungry: batch 64 at 32 pairs ran out of memory on a T4.
- On a T4, Titans reaches the 48-pair stage in about 350 steps (~3 minutes); a full 2000-step
  run plus evaluation takes about 20-25 minutes.
- On the default 48-pair test streams, Titans (seed 0) showed no forgetting under covariate,
  label or domain shift: the stream never exceeds what the memory was trained to hold. Only
  the conflict (concept) shift caused errors. That is why `eval_long.py` exists.
- Fast/slow Titans: fast memory updates every 4 tokens, slow memory every 16; a learned gate
  mixes them (`models.py`).
- HOPE: no official code. If a community reproduction's CMS layer can be extracted, add it to
  `MEMORIES` in `models.py`.
