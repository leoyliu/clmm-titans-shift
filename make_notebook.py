"""Build run_colab.ipynb from the current code files (run after editing any .py file)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [md("""
# CLMM project: Titans vs. multi-timescale memory under distribution shift

**Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**.
It trains Titans, fast/slow Titans and DeltaNet (3 seeds each), evaluates all shift settings,
plots the results and downloads a zip of `results/`.

Watch the training logs: recall accuracy should reach 90%+ before the shift results mean anything.
"""),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    code("!pip install -q titans-pytorch matplotlib\n"
         "!pip install -q flash-linear-attention || echo 'fla install failed: DeltaNet will be skipped'"),
    md("## Code files (written to disk)")]

for name in ["data.py", "models.py", "train_eval.py", "plot.py", "eval_long.py"]:
    src = open(os.path.join(HERE, name)).read()
    cells.append(code(f"%%writefile {name}\n{src}"))

cells += [
    md("""
## 1. Quick check: one Titans run
Look at the training accuracy before running everything. If it stays low, change STEPS or the
learning rate (`--lr`) in the next cells.
"""),
    code("STEPS = 2000   # Titans reaches the 48-pair stage in ~350 steps on a T4\n"
         "!python train_eval.py --memory titans --seed 0 --steps {STEPS}"),
    md("## 2. Everything else (seed 0 of each model first; each run is roughly 20-30 min on a T4)"),
    code("""
# Seed 0 of every model first (enough for the presentation), then seeds 1 and 2.
# Skips runs that are already done, so it is safe to re-run after a disconnect.
# After each round: long-stream evaluation (4 phases x 24 pairs) and fresh plots.
import os
STEPS = 2000
done = lambda m, s: os.path.exists(f"results/{m}_seed{s}_eval.json")
for s in [0, 1, 2]:
    for m in ["titans", "fastslow", "deltanet"]:
        if done(m, s):
            continue
        print(f"\\n===== {m} seed {s} =====")
        !python train_eval.py --memory {m} --seed {s} --steps {STEPS} || echo "!!! {m} seed {s} failed, continuing"
    print(f"\\n===== long-stream evaluation after seed {s} =====")
    !python eval_long.py
    !python plot.py results
    !python plot.py results_long
"""),
    md("## 3. Summary and plots"),
    code("""
import pandas as pd
from IPython.display import Image, display
for d in ["results", "results_long"]:
    print(d)
    display(pd.read_csv(f"{d}/summary.csv"))
    for f in ["forgetting.png", "plasticity.png"]:
        display(Image(f"{d}/{f}"))
display(Image("results/training_curves.png"))
"""),
    code("""
import glob
for f in sorted(glob.glob("results_long/R_*_abrupt.png")):
    display(Image(f))
"""),
    md("## 4. Download results"),
    code("""
!zip -qr results.zip results results_long
from google.colab import files
files.download("results.zip")
"""),
]

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
with open(os.path.join(HERE, "run_colab.ipynb"), "w") as f:
    json.dump(nb, f, indent=1)
print("wrote run_colab.ipynb with", len(cells), "cells")
