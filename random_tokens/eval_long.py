"""
Re-evaluate saved models on LONGER test streams, so the memory is under capacity pressure.

The default evaluation (3 phases x 16 pairs = 48 pairs) never exceeds the longest training
length, and Titans forgets nothing there. Here the stream is 4 phases x 24 pairs = 96 pairs
by default (twice the training length). The 'none' shift at the same length is the control:
it shows forgetting caused by load alone, so each shift's extra forgetting is its own effect.
96 pairs is the most the 'none' and 'label' shifts allow (they draw keys from 100 tokens).

  python eval_long.py                         # every results/*_seed*.pt not yet evaluated
  python eval_long.py --only titans           # just one model type
  python plot.py results_long                 # plots for the long-stream results
"""
import argparse, glob, json, os, re
import torch
from data import VOCAB, SHIFTS, PATTERNS, set_token_map
from models import RecallModel
from train_eval import evaluate

p = argparse.ArgumentParser()
p.add_argument("--n_phases", type=int, default=4)
p.add_argument("--n_pairs", type=int, default=24)
p.add_argument("--src", default="results")
p.add_argument("--out", default="results_long")
p.add_argument("--only", default=None, help="comma-separated model types, e.g. titans,fastslow")
p.add_argument("--dim", type=int, default=128)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--shifts", nargs="+", choices=SHIFTS, default=SHIFTS, help="e.g. --shifts conflict none")
p.add_argument("--force", action="store_true", help="Recompute instead of skipping existing JSON")
p.add_argument("--eval_bs", type=int, default=16)
p.add_argument("--n_streams", type=int, default=128)
a = p.parse_args()
assert a.n_phases * a.n_pairs <= 100, "none/label shifts draw all keys from 100 tokens"

os.makedirs(a.out, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
for ckpt in sorted(glob.glob(f"{a.src}/*_seed*.pt")):
    name = os.path.basename(ckpt)[:-3]
    mem = re.match(r"(.+)_seed\d+$", name).group(1)
    out_file = f"{a.out}/{name}_eval.json"
    if (a.only and mem not in a.only.split(",")) or (os.path.exists(out_file) and not a.force):
        continue
    set_token_map(int(re.search(r"_seed(\d+)$", name).group(1)))  # same token ids as in training
    model = RecallModel(mem, VOCAB, dim=a.dim, n_layers=a.layers).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    results = {}
    for shift in a.shifts:
        for pattern in PATTERNS:
            r = evaluate(model, shift, pattern, device, n_phases=a.n_phases, n_pairs=a.n_pairs,
                         n_streams=a.n_streams, eval_bs=a.eval_bs)
            results[f"{shift}/{pattern}"] = r
            print(f"{name:16s} {shift:9s} {pattern:7s}  forgetting {r['forgetting']:+.3f}  "
                  f"plasticity {r['plasticity']:.3f}  final avg acc {r['final_avg_acc']:.3f}",
                  flush=True)
            if shift == "conflict":
                fmt = lambda v: "N/A" if v is None else f"{v:.3f}"
                print(f"  overwrite {fmt(r['overwrite_accuracy'])}  stale {fmt(r['stale_binding_error'])}  "
                      f"unaffected forgetting {fmt(r['unaffected_forgetting'])}  "
                      f"updated n={r['updated_count']} unaffected n={r['unaffected_count']}", flush=True)
    with open(out_file, "w") as f:
        json.dump({**results, "_config": {"n_phases": a.n_phases, "n_pairs": a.n_pairs, "n_streams": a.n_streams, "shifts": a.shifts, "metric_version": 2}}, f, indent=1)
