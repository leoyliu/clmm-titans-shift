"""
Synthetic multi-query associative recall (MQAR) data with distribution shift.

Token layout (vocabulary size VOCAB = 400):
  keys   are tokens in [0, 200)
  values are tokens in [200, 400)

A "phase" is a block of key-value pairs:  k1 v1 k2 v2 ...
A test stream is several phases in a row; the distribution changes between phases.
Phases alternate A, B, A, B, ... where A is the base distribution and B is the shifted one.

Shift types (what phase B changes):
  none       nothing (control: same distribution, fresh keys)
  covariate  keys come from a new range, values from the same range
  label      keys from the same range, values from a new range
  domain     both keys and values come from new ranges
  conflict   B re-uses keys already seen and binds them to NEW values (concept shift)

Shift patterns:
  abrupt     every pair of phase B comes from B's distribution
  gradual    within phase B, pair t comes from B with probability t / (n - 1), else from A

Keys never repeat across phases, except on purpose in the conflict setting.

RANDOM-TOKEN VERSION (final report robustness check): the generator below works on 400 "logical"
tokens exactly as before, and every token is then mapped to a random id in a vocabulary of 10,000.
The map is drawn per training seed (set_token_map), so keys and values are unordered ids that
differ across runs. The model embeds and predicts over all 10,000 ids.
"""
import torch

KEY_SPACE = 200
VAL_SPACE = 200
LOGICAL_VOCAB = KEY_SPACE + VAL_SPACE

BASE_K, NEW_K = (0, 100), (100, 200)
BASE_V, NEW_V = (KEY_SPACE, KEY_SPACE + 100), (KEY_SPACE + 100, KEY_SPACE + 200)
SHIFTS = ["none", "covariate", "label", "domain", "conflict"]
PATTERNS = ["abrupt", "gradual"]


def dist(shift, shifted):
    """(key_range, value_range) of distribution A (shifted=False) or B (shifted=True)."""
    if not shifted or shift in ("none", "conflict"):
        return BASE_K, BASE_V
    return {"covariate": (NEW_K, BASE_V),
            "label": (BASE_K, NEW_V),
            "domain": (NEW_K, NEW_V)}[shift]


def _fresh_key(rng, used, gen):
    """One key from [lo, hi) not used before in this stream."""
    lo, hi = rng
    free = [k for k in range(lo, hi) if k not in used]
    k = free[torch.randint(len(free), (1,), generator=gen).item()]
    used.add(k)
    return k


def sample_phase(shift, phase_idx, n_pairs, pattern, used, seen_keys, gen):
    """Sample the key-value pairs of one phase.
    used:      keys already used in this stream (for non-conflict shifts, never re-used)
    seen_keys: keys of earlier phases (conflict phases re-bind these)"""
    shifted_phase = phase_idx % 2 == 1
    keys, vals = [], []
    conflict_pool = [k for k in seen_keys if k not in keys]
    for t in range(n_pairs):
        if not shifted_phase:
            from_b = False
        elif pattern == "abrupt":
            from_b = True
        else:  # gradual: B's share grows from 0 to 1 across the phase
            from_b = torch.rand(1, generator=gen).item() < t / max(n_pairs - 1, 1)
        k_rng, v_rng = dist(shift, from_b)
        if shift == "conflict" and from_b and conflict_pool:
            k = conflict_pool.pop(torch.randint(len(conflict_pool), (1,), generator=gen).item())
        else:
            k = _fresh_key(k_rng, used, gen)
        v = torch.randint(v_rng[0], v_rng[1], (1,), generator=gen).item()
        keys.append(k)
        vals.append(v)
    return torch.tensor(keys), torch.tensor(vals)


# ---------- training data: no shift ----------
def _train_batch_logical(batch_size, n_pairs=16, n_queries=16, gen=None):
    """Plain MQAR batch, no shift. Each sequence draws keys and values from the whole
    vocabulary, so the model has seen every token before testing.
    Returns x = [k1 v1 ... kn vn q1 ... qm], y = values of the queried keys."""
    xs, ys = [], []
    for _ in range(batch_size):
        k = torch.randperm(KEY_SPACE, generator=gen)[:n_pairs]
        v = torch.randint(KEY_SPACE, LOGICAL_VOCAB, (n_pairs,), generator=gen)
        idx = torch.randint(n_pairs, (n_queries,), generator=gen)
        xs.append(torch.cat([torch.stack([k, v], 1).flatten(), k[idx]]))
        ys.append(v[idx])
    return torch.stack(xs), torch.stack(ys)


# ---------- test stream with shift ----------
def _test_stream_logical(shift="covariate", pattern="abrupt", n_phases=3, n_pairs=16, seed=0):
    """One test stream.
    Returns:
      context: LongTensor, all phases concatenated (what the memory reads)
      phases:  list of (keys, values, end_position); end_position is where the phase
               ends in `context`, so we can query right after it.
    For 'conflict' the correct answer to a key is its LATEST value."""
    gen = torch.Generator().manual_seed(seed)
    used, seen, phases, chunks, pos = set(), [], [], [], 0
    for i in range(n_phases):
        k, v = sample_phase(shift, i, n_pairs, pattern, used, seen, gen)
        chunk = torch.stack([k, v], 1).flatten()
        pos += len(chunk)
        chunks.append(chunk)
        phases.append((k, v, pos))
        seen.extend(k.tolist())
    return torch.cat(chunks), phases


# ---------- random token ids ----------
VOCAB = 10_000
_MAP = None


def set_token_map(seed):
    """Choose 400 distinct random ids out of 10,000 for the 400 logical tokens (per seed)."""
    global _MAP
    g = torch.Generator().manual_seed(777_000 + seed)
    _MAP = torch.randperm(VOCAB, generator=g)[:LOGICAL_VOCAB]


set_token_map(0)


def train_batch(batch_size, n_pairs=16, n_queries=16, gen=None):
    x, y = _train_batch_logical(batch_size, n_pairs, n_queries, gen)
    return _MAP[x], _MAP[y]


def test_stream(shift="covariate", pattern="abrupt", n_phases=3, n_pairs=16, seed=0):
    ctx, phases = _test_stream_logical(shift, pattern, n_phases, n_pairs, seed)
    return _MAP[ctx], [(_MAP[k], _MAP[v], pos) for k, v, pos in phases]


if __name__ == "__main__":
    x, y = train_batch(2)
    print("train x", tuple(x.shape), "y", tuple(y.shape))
    for s in SHIFTS:
        for p in PATTERNS:
            ctx, ph = test_stream(s, p)
            ks = [set(k.tolist()) for k, _, _ in ph]
            print(f"{s:9s} {p:7s} len={len(ctx)}  B keys {ph[1][0][:5].tolist()}  "
                  f"B vals {ph[1][1][:3].tolist()}  keys shared A/B: {len(ks[0] & ks[1])}")
