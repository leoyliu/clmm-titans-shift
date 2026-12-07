"""
Summarize and plot everything in results/.

  python plot.py                 # reads results/*_eval.json and *_train.json

Writes to results/:
  summary.csv                    mean and std over seeds, per model x shift x pattern
  forgetting.png                 forgetting by shift type, one bar per model (abrupt / gradual panels)
  plasticity.png                 same for plasticity
  R_<memory>_<shift>_<pattern>.png   accuracy matrix heatmaps (seed-averaged), abrupt pattern
  training_curves.png            training accuracy per model and seed
"""
import csv, glob, json, os, re, sys, warnings
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", "Mean of empty slice")   # upper triangle of R is empty by design

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
SHIFTS = ["none", "covariate", "label", "domain", "conflict"]
PATTERNS = ["abrupt", "gradual"]
NAMES = {"titans": "Titans", "fastslow": "Fast/slow Titans", "deltanet": "DeltaNet"}
COLORS = {"titans": "#2f6fb0", "fastslow": "#d9822b", "deltanet": "#3a9a5b"}


def load():
    runs = defaultdict(list)          # memory -> list of eval dicts (one per seed)
    for f in sorted(glob.glob(f"{OUT}/*_eval.json")):
        mem = re.match(r"(.+)_seed\d+_eval\.json", os.path.basename(f)).group(1)
        runs[mem].append(json.load(open(f)))
    return {m: runs[m] for m in NAMES if m in runs}


def write_summary(runs):
    with open(f"{OUT}/summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "shift", "pattern", "seeds",
                    "forgetting_mean", "forgetting_std", "plasticity_mean", "plasticity_std",
                    "final_avg_acc_mean", "phase_A_final_acc_mean"])
        for m, rs in runs.items():
            for s in SHIFTS:
                for p in PATTERNS:
                    k = f"{s}/{p}"
                    get = lambda key: np.array([r[k][key] for r in rs])
                    w.writerow([NAMES[m], s, p, len(rs),
                                f"{get('forgetting').mean():.3f}", f"{get('forgetting').std():.3f}",
                                f"{get('plasticity').mean():.3f}", f"{get('plasticity').std():.3f}",
                                f"{get('final_avg_acc').mean():.3f}",
                                f"{get('phase_A_final_acc').mean():.3f}"])


def bar_metric(runs, metric, ylabel):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    width = 0.8 / max(len(runs), 1)
    x = np.arange(len(SHIFTS))
    for ax, p in zip(axes, PATTERNS):
        for i, (m, rs) in enumerate(runs.items()):
            vals = np.array([[r[f"{s}/{p}"][metric] for s in SHIFTS] for r in rs])
            ax.bar(x + (i - (len(runs) - 1) / 2) * width, vals.mean(0), width,
                   yerr=vals.std(0) if len(rs) > 1 else None, capsize=3,
                   color=COLORS[m], label=NAMES[m])
        ax.set_xticks(x, SHIFTS)
        ax.set_title(f"{p} shift")
        ax.axhline(0, color="#999", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{metric}.png", dpi=160)
    plt.close(fig)


def heatmaps(runs):
    for m, rs in runs.items():
        for s in SHIFTS:
            R = np.array([[[np.nan if v is None else v for v in row]
                            for row in r[f"{s}/abrupt"]["R"]] for r in rs], dtype=float)
            R = np.nanmean(R, 0)
            fig, ax = plt.subplots(figsize=(3.4, 3))
            im = ax.imshow(R, vmin=0, vmax=1, cmap="Blues")
            n = R.shape[0]
            for i in range(n):
                for j in range(n):
                    if not np.isnan(R[i, j]):
                        ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center",
                                color="white" if R[i, j] > 0.6 else "black", fontsize=9)
            ax.set_xticks(range(n), [f"phase {j}" for j in range(n)])
            ax.set_yticks(range(n), [f"after {i}" for i in range(n)])
            ax.set_title(f"{NAMES[m]}: {s}", fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.046)
            fig.tight_layout()
            fig.savefig(f"{OUT}/R_{m}_{s}_abrupt.png", dpi=160)
            plt.close(fig)


def training_curves():
    files = sorted(glob.glob(f"{OUT}/*_train.json"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for f in files:
        mem = re.match(r"(.+)_seed\d+_train\.json", os.path.basename(f)).group(1)
        c = json.load(open(f))["curve"]
        ax.plot([e["step"] for e in c], [e["train_acc"] for e in c],
                color=COLORS.get(mem, "#666"), alpha=0.8, lw=1.4)
    for m in NAMES:
        if any(os.path.basename(f).startswith(m + "_") for f in files):
            ax.plot([], [], color=COLORS[m], label=NAMES[m])
    ax.set_xlabel("training step")
    ax.set_ylabel("recall accuracy (train batch)")
    ax.set_ylim(0, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/training_curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    runs = load()
    if not runs:
        sys.exit(f"no *_eval.json files in {OUT}/")
    write_summary(runs)
    bar_metric(runs, "forgetting", "forgetting (accuracy drop)")
    bar_metric(runs, "plasticity", "plasticity (accuracy on new phase)")
    heatmaps(runs)
    training_curves()
    print(f"wrote summary.csv and plots to {OUT}/")
