#!/usr/bin/env bash
# Run every model x seed, then make the summary table and plots.
# Usage: bash run_all.sh            (all models, seeds 0 1 2)
#        MODELS="titans" SEEDS="0" bash run_all.sh
MODELS=${MODELS:-"titans fastslow deltanet"}
SEEDS=${SEEDS:-"0 1 2"}
STEPS=${STEPS:-2000}

for m in $MODELS; do
  for s in $SEEDS; do
    echo "=== $m seed $s ==="
    python train_eval.py --memory "$m" --seed "$s" --steps "$STEPS" \
      || echo "!!! $m seed $s failed, continuing"
  done
done
python plot.py results
