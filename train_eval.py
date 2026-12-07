"""
Train a small memory model on plain associative recall (no shift), freeze it, then test
how its test-time memory handles distribution shift.

  python train_eval.py --memory titans   --seed 0
  python train_eval.py --memory fastslow --seed 0
  python train_eval.py --memory deltanet --seed 0      # needs CUDA + flash-linear-attention
  python train_eval.py --memory titans --seed 0 --eval_only   # re-evaluate a saved model

Writes to results/:
  <memory>_seed<seed>.pt          trained weights
  <memory>_seed<seed>_train.json  training curve
  <memory>_seed<seed>_eval.json   R matrix, forgetting, plasticity for every shift x pattern
"""
import argparse, json, os, random, time
import torch
import torch.nn.functional as F
from data import VOCAB, SHIFTS, PATTERNS, train_batch, test_stream
from models import RecallModel, MEMORIES


STAGES = (8, 16, 32, 48)   # number of key-value pairs; 48 = longest test stream


def train(model, steps, device, bs, lr, token_budget=2400, log_every=100):
    """Adaptive curriculum: train on 8 pairs until running accuracy passes 90%, then 16,
    32, and finally a random mix of all lengths up to 48. Recall models trained on long
    sequences from the start often stay at chance. Learning rate: 100-step warm-up, constant,
    then linear decay over the last 20% of steps."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100, max(0.05, (steps - s) / (0.2 * steps))))
    curve, t0, stage, ema = [], time.time(), 0, 0.0
    for step in range(1, steps + 1):
        if stage < len(STAGES) - 1:
            n_pairs = STAGES[stage]
        else:
            n_pairs = random.choice(STAGES)
        n_queries = min(16, n_pairs)
        # Token budget: longer sequences get smaller batches. Titans' memory keeps per-chunk
        # weights for the backward pass, so GPU memory grows with batch x sequence length
        # (batch 64 x 80 tokens already needs ~14 GB on a T4).
        seq_len = 2 * n_pairs + n_queries
        cur_bs = max(8, min(bs, token_budget // seq_len))
        x, y = train_batch(cur_bs, n_pairs=n_pairs, n_queries=n_queries)
        x, y = x.to(device), y.to(device)
        logits = model(x)[:, -n_queries:]
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        acc = (logits.argmax(-1) == y).float().mean().item()
        ema = 0.95 * ema + 0.05 * acc
        if stage < len(STAGES) - 1 and ema > 0.9:
            stage += 1
            ema = 0.0
            print(f"step {step:5d}  -> curriculum stage {stage}: up to {STAGES[stage]} pairs",
                  flush=True)
        if step % log_every == 0 or step == steps:
            curve.append({"step": step, "loss": loss.item(), "train_acc": acc, "stage": stage,
                          "max_pairs": STAGES[stage], "seconds": round(time.time() - t0, 1)})
            print(f"step {step:5d}  loss {loss.item():.3f}  train acc {acc:6.1%}  "
                  f"pairs<= {STAGES[stage]}  ({time.time() - t0:.0f}s)", flush=True)
    if stage < len(STAGES) - 1:
        print(f"WARNING: curriculum only reached {STAGES[stage]} pairs; shift results on longer "
              f"streams will be unreliable. Increase --steps.", flush=True)
    return curve, stage == len(STAGES) - 1


@torch.no_grad()
def evaluate(model, shift, pattern, device, n_phases=3, n_pairs=16, n_streams=128, eval_bs=32):
    """R[i][j] = recall accuracy on the keys of phase j, queried right after phase i ends.
    For 'conflict' the correct answer is the latest value bound to a key."""
    model.eval()
    streams = [test_stream(shift, pattern, n_phases, n_pairs, seed=10_000 + s)
               for s in range(n_streams)]
    R = [[None] * n_phases for _ in range(n_phases)]
    for i in range(n_phases):
        for j in range(i + 1):
            xs, ys = [], []
            for ctx, phases in streams:
                latest = {}
                for k, v, _ in phases[: i + 1]:
                    latest.update(zip(k.tolist(), v.tolist()))
                q = phases[j][0]
                xs.append(torch.cat([ctx[: phases[i][2]], q]))
                ys.append(torch.tensor([latest[k] for k in q.tolist()]))
            x, y = torch.stack(xs), torch.stack(ys)
            correct = 0
            for b in range(0, len(x), eval_bs):          # small batches to bound GPU memory
                xb, yb = x[b:b + eval_bs].to(device), y[b:b + eval_bs].to(device)
                correct += (model(xb)[:, -yb.shape[1]:].argmax(-1) == yb).sum().item()
            R[i][j] = correct / y.numel()
    model.train()
    last = n_phases - 1
    return {
        "R": R,
        # drop from the best accuracy a phase ever had to its accuracy at the end
        "forgetting": sum(max(R[t][j] for t in range(j, n_phases)) - R[last][j]
                          for j in range(last)) / last,
        # accuracy on each phase right after reading it
        "plasticity": sum(R[i][i] for i in range(n_phases)) / n_phases,
        "final_avg_acc": sum(R[last][j] for j in range(n_phases)) / n_phases,
        # accuracy on the first phase (A) at the end of the stream
        "phase_A_final_acc": R[last][0],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--memory", default="titans", choices=list(MEMORIES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--token_budget", type=int, default=2400,
                   help="max tokens per training batch; lower it if the GPU runs out of memory")
    p.add_argument("--n_streams", type=int, default=128)
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.out}/{a.memory}_seed{a.seed}"

    model = RecallModel(a.memory, VOCAB, dim=a.dim, n_layers=a.layers).to(device)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"{a.memory} seed {a.seed}: {n_params / 1e6:.2f}M params on {device}", flush=True)

    if a.eval_only:
        model.load_state_dict(torch.load(f"{tag}.pt", map_location=device))
    else:
        curve, finished = train(model, a.steps, device, a.batch_size, a.lr, a.token_budget)
        torch.save(model.state_dict(), f"{tag}.pt")
        with open(f"{tag}_train.json", "w") as f:
            json.dump({"args": vars(a), "params": n_params, "curriculum_finished": finished,
                       "curve": curve}, f, indent=1)

    results = {}
    for shift in SHIFTS:
        for pattern in PATTERNS:
            r = evaluate(model, shift, pattern, device, n_streams=a.n_streams)
            results[f"{shift}/{pattern}"] = r
            print(f"{shift:9s} {pattern:7s}  forgetting {r['forgetting']:+.3f}  "
                  f"plasticity {r['plasticity']:.3f}  final avg acc {r['final_avg_acc']:.3f}",
                  flush=True)
    with open(f"{tag}_eval.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
