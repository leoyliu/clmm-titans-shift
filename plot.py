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


NEW_METRICS = ["overwrite_accuracy", "stale_binding_error", "other_error",
               "unaffected_forgetting", "unaffected_before_accuracy", "unaffected_after_accuracy"]
COUNTS = ["updated_count", "overwrite_correct", "stale_count", "other_error_count",
          "unaffected_count", "unaffected_before_correct", "unaffected_after_correct"]


def metric_values(rs, setting, metric):
    return np.array([r[setting][metric] for r in rs
                     if setting in r and r[setting].get(metric) is not None], dtype=float)


def stats(vals):
    # Sample SD over independent training seeds; undefined for fewer than 2.
    return (float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else None) if len(vals) else (None, None)


def write_summary(runs):
    with open(f"{OUT}/summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        old = ["forgetting", "plasticity", "final_avg_acc", "phase_A_final_acc"]
        cols = ["model", "shift", "pattern", "seeds"]
        for metric in old + NEW_METRICS:
            cols.extend([metric + "_mean", metric + "_std", metric + "_n_seeds"])
        cols.extend([k + "_sum" for k in COUNTS])
        w.writerow(cols)
        for m, rs in runs.items():
            for s in SHIFTS:
                for p in PATTERNS:
                    setting = f"{s}/{p}"
                    present = [r for r in rs if setting in r]
                    if not present:
                        continue
                    row = [NAMES[m], s, p, len(present)]
                    for metric in old + NEW_METRICS:
                        vals = metric_values(present, setting, metric)
                        mean, sd = stats(vals)
                        row.extend(["" if mean is None else f"{mean:.6f}",
                                    "" if sd is None else f"{sd:.6f}", len(vals)])
                    for k in COUNTS:
                        vals = metric_values(present, setting, k)
                        row.append(int(vals.sum()) if len(vals) else "")
                    w.writerow(row)


def bar_metric(runs, metric, ylabel, shifts=None):
    shifts = shifts or SHIFTS
    shifts = [s for s in shifts if any(len(metric_values(rs, f"{s}/{p}", metric))
                                       for rs in runs.values() for p in PATTERNS)]
    if not shifts:
        return
    fig, axes = plt.subplots(1, 2, figsize=(max(7, len(shifts)*2.2), 3.8), sharey=True)
    width = 0.8 / max(len(runs), 1)
    x = np.arange(len(shifts))
    for ax, p in zip(axes, PATTERNS):
        for i, (m, rs) in enumerate(runs.items()):
            for j, s in enumerate(shifts):
                vals = metric_values(rs, f"{s}/{p}", metric)
                mean, sd = stats(vals)
                pos = x[j] + (i - (len(runs)-1)/2) * width
                if mean is None:
                    ax.text(pos, 0.012, "N/A", rotation=90, fontsize=7, ha="center")
                    continue
                ax.bar(pos, mean, width, yerr=sd, capsize=3,
                       color=COLORS[m], label=NAMES[m] if j == 0 else None)
        ax.set_xticks(x, shifts)
        ax.set_title(f"{p} shift")
        ax.axhline(0, color="#999", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    if metric in ("overwrite_accuracy", "stale_binding_error", "other_error"):
        axes[0].set_ylim(0, 1.05)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=COLORS[m], label=NAMES[m]) for m in runs], frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{metric}.png", dpi=160)
    plt.close(fig)


def conflict_breakdown(runs):
    metrics = ("overwrite_accuracy", "stale_binding_error", "other_error")
    colors = ("#4c956c", "#bf6663", "#b9bdc5")
    names = ("Correct latest value", "Stale value", "Other error")
    if not any(len(metric_values(rs, f"conflict/{p}", metrics[0])) for rs in runs.values() for p in PATTERNS):
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
    for ax, p in zip(axes, PATTERNS):
        for i, (m, rs) in enumerate(runs.items()):
            eligible = [r for r in rs if all(r.get(f"conflict/{p}", {}).get(k) is not None for k in metrics)]
            if not eligible:
                ax.text(0.02, i, "N/A", va="center")
                continue
            left = 0.
            for k, color in zip(metrics, colors):
                v = metric_values(eligible, f"conflict/{p}", k).mean()
                ax.barh(i, v, left=left, color=color)
                if v >= .08:
                    ax.text(left+v/2, i, f"{v:.0%}", ha="center", va="center", fontsize=9)
                left += v
        ax.set_yticks(range(len(runs)), [NAMES[m] for m in runs])
        ax.invert_yaxis()
        ax.set_title(p.capitalize())
        ax.set_xlim(0, 1)
        ax.set_xlabel("Fraction of updated-key predictions")
        ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,names)], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .10, 1, 1))
    fig.savefig(f"{OUT}/conflict_breakdown.png", dpi=160)
    plt.close(fig)


def heatmaps(runs):
    for m, rs in runs.items():
        for s in SHIFTS:
            present = [r for r in rs if f"{s}/abrupt" in r]
            if not present:
                continue
            R = np.array([[[np.nan if v is None else v for v in row]
                            for row in r[f"{s}/abrupt"]["R"]] for r in present], dtype=float)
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
    bar_metric(runs, "overwrite_accuracy", "Overwrite accuracy", ["conflict"])
    bar_metric(runs, "stale_binding_error", "Stale-binding error rate", ["conflict"])
    bar_metric(runs, "unaffected_forgetting", "Net unaffected-key accuracy drop", ["conflict", "none"])
    conflict_breakdown(runs)
    heatmaps(runs)
    training_curves()
    print(f"wrote summary.csv and plots to {OUT}/")
