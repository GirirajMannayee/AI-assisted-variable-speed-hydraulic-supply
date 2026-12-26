"""Demand cycles, demand forecasters and forecast features (evidence classes C2 and C4).

A machine cycle is a sequence of segments with a level and a duration. Successive cycles repeat the same recipe
with timing jitter and small level changes. The PLC knows the current sequence step (when it started) and the levels
and durations of the last five completed cycles, but not when the next step will occur. Only this past information is used."""
import numpy as np

TS = 0.01          # PLC sample, s
HORIZON = 0.10     # forecast horizon, s
NOISE = 0.3        # SD of the measured demand signal, L/min
HISTORY = 5        # completed cycles kept by the PLC
FEATURES = ["elapsed_in_step_s", "mean_previous_duration_s", "sd_previous_duration_s", "remaining_time_s",
            "remaining_in_sd", "expected_change_L_min"]


def random_recipe(rng):
    k = rng.integers(3, 6); lv = [rng.uniform(12, 50)]
    while len(lv) < k:
        x = rng.uniform(12, 50)
        if abs(x - lv[-1]) >= 8 and (len(lv) < k - 1 or abs(x - lv[0]) >= 8):
            lv.append(x)
    return np.array(lv), rng.uniform(2.0, 6.0, k)


def realise(levels, durs, rng, jitter, level_sd=0.5):
    return np.clip(levels + rng.normal(0, level_sd, len(levels)), 5, 50), \
        np.maximum(durs + rng.normal(0, jitter, len(durs)), 0.5)


def signal(levels, durs, t, next_level):
    edges = np.concatenate([[0], np.cumsum(durs)])
    i = np.searchsorted(edges, t, side="right") - 1
    lv = np.append(levels, next_level)
    return lv[np.minimum(i, len(levels))], np.minimum(i, len(levels)), edges


def features(cur, hist, t, rng, noise=NOISE):
    """Measured demand, expected next level and learner inputs on the PLC grid t (s) for one cycle.
    cur = (levels, durations) of the running cycle; hist = list of the previous cycles (same tuples)."""
    levels, durs = cur; HL = np.mean([h[0] for h in hist], axis=0); D = np.array([h[1] for h in hist])
    q, i, edges = signal(levels, durs, t, levels[-1]); i = np.minimum(i, len(levels) - 1)
    m = q + rng.normal(0, noise, len(t)); el = t - edges[i]; mu, sd = D.mean(0)[i], D.std(0, ddof=1)[i]
    nxt = np.append(HL, HL[-1])[i + 1]; rem = mu - el
    return m, nxt, np.column_stack([el, mu, sd, rem, rem / (sd + 0.01), nxt - m]), q


def combine(m, nxt, prob):
    """Expected demand one horizon ahead: measured demand plus the probability-weighted expected step."""
    return m + prob * (nxt - m)


def repeat_rule(X):
    """Rule without learning: a step is due when the mean previous duration has elapsed, less one horizon."""
    return (X[:, 3] <= HORIZON).astype(float)


def history(levels, durs, rng, jitter, n=HISTORY):
    return [realise(levels, durs, rng, jitter) for _ in range(n)]


def dataset(seed, n_recipes, jitter=(0.0, 0.15), cycles=3):
    """Learner inputs, step-within-horizon label, true future demand and recipe identifier."""
    rng = np.random.default_rng(seed); out = [[] for _ in range(6)]
    for r in range(n_recipes):
        lv, du = random_recipe(rng); j = rng.uniform(*jitter); hist = history(lv, du, rng, j)
        for c in range(cycles):
            cur = realise(lv, du, rng, j); t = np.arange(0, cur[1][:-1].sum() + 0.5, TS)
            m, nxt, X, _ = features(cur, hist, t, rng); y, i1, e = signal(*cur, t + HORIZON, cur[0][-1])
            _, i0, _ = signal(*cur, t, cur[0][-1]); d = np.min(np.abs(t[:, None] - e[None, 1:-1]), axis=1)
            keep = (d < 0.75) | (rng.random(len(t)) < 0.05)
            for L, v in zip(out, (X, (i1 > i0).astype(int), y, np.full(len(t), r), m, nxt)): L.append(v[keep])
            hist = hist[1:] + [cur]
    return [np.vstack(out[0])] + [np.concatenate(o) for o in out[1:]]
