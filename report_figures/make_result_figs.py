# Final 3-seed slide figures, read directly from the result files in ../results.
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "../results"
M = {"titans": "Titans", "fastslow": "Fast/slow Titans", "deltanet": "DeltaNet"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 12, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK, "ytick.color": INK2,
                     "axes.titlecolor": INK, "axes.titlesize": 13})
def load(d, m, s): return json.load(open(f"{R}/{d}/{m}_seed{s}_eval.json"))
def vals(d, m, setting, key): return np.array([load(d, m, s)[setting][key] for s in range(3)])

# ---- slide 7: what the model answers right after a fact update (conflict, abrupt) ----
NEW, OLD, OTH = "#2B5BAE", "#C77A1E", "#D3D3D3"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
summary = {}
for ax, (d, title) in zip(axes, [("main_48pairs", "48-pair streams"), ("main_96pairs", "96-pair streams")]):
    x = np.arange(3)
    for i, m in enumerate(M):
        ow, st, ot = (vals(d, m, "conflict/abrupt", k) for k in ("overwrite_accuracy", "stale_binding_error", "other_error"))
        summary[(d, m)] = (ow.mean(), ow.std(ddof=1), st.mean(), ot.mean())
        b = 0
        for v, c in [(ow.mean(), NEW), (st.mean(), OLD), (ot.mean(), OTH)]:
            ax.bar(i, v, 0.6, bottom=b, color=c, edgecolor="white", linewidth=1.5, zorder=3); b += v
        ax.errorbar(i, ow.mean(), yerr=ow.std(ddof=1), color=INK, capsize=3, lw=1, zorder=4)
        ax.text(i, ow.mean() / 2, f"{ow.mean():.0%}", ha="center", va="center", color="white", fontsize=13, fontweight="bold", zorder=5)
        ax.text(i, ow.mean() + st.mean() / 2, f"{st.mean():.0%}", ha="center", va="center", color="white", fontsize=13, fontweight="bold", zorder=5)
    ax.set_xticks(x, list(M.values())); ax.set_title(title)
    ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=0)
axes[0].set_ylabel("answers right after the update")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=NEW, label="new (correct) value"), Patch(color=OLD, label="old value"), Patch(color=OTH, label="other")],
           loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig("fact_update.png", dpi=200, facecolor="white")

# ---- slide 6: long streams, no-shift control vs ordinary shifts ----
fig, ax = plt.subplots(figsize=(7.2, 4.0))
x = np.arange(3); w = 0.36
ctrl = {m: vals("main_96pairs", m, "none/abrupt", "forgetting") for m in M}
ordn = {m: np.mean([vals("main_96pairs", m, f"{s}/abrupt", "forgetting") for s in ("covariate", "label", "domain")], axis=0) for m in M}
for j, (lab, data, col) in enumerate([("no shift (control)", ctrl, "#9C9C9C"), ("covariate / label / domain shift", ordn, "#2B5BAE")]):
    mean = [data[m].mean() for m in M]; sd = [data[m].std(ddof=1) for m in M]
    ax.bar(x + (j - .5) * w, mean, w - .04, yerr=sd, color=col, label=lab,
           error_kw=dict(ecolor=INK2, elinewidth=1, capsize=3), zorder=3)
    for xi, v in zip(x + (j - .5) * w, mean):
        ax.text(xi, v + 0.006, f"{v:.1%}", ha="center", va="bottom", fontsize=10, color=INK)
ax.set_xticks(x, list(M.values())); ax.set_ylabel("forgetting at 96 pairs")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.set_ylim(0, 0.16)
ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=0)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("ordinary_shift.png", dpi=200, facecolor="white")

for k, v in summary.items(): print(k, [round(t, 3) for t in v])
for m in M: print(m, "ctrl", round(ctrl[m].mean(), 4), "ordinary", round(ordn[m].mean(), 4))
