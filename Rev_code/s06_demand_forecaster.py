"""Demand forecaster: training, model selection in closed loop on validation recipes, open-loop test (C4).
Manuscript Sections 2.5, 2.7 and 3.3, Table 5. Recipes are split by identifier; test recipes are used once."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle, time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from common import *
from plant import *
from demand import *
from supervisor import validate
KP, KI = 4.0, 10.0    # identical for S2 and S3
MODEL = DATA / "demand_forecaster.pkl"


def transition_shape(prob, change, boost, boost_s, under, under_s):
    """GA-tuned boost or undershoot (rpm) added when the forecaster first announces a step."""
    d = np.zeros(len(prob)); on = prob > 0.5; e = np.where(on & ~np.concatenate([[False], on[:-1]]) & (np.abs(change) > 5))[0]
    last = -10 ** 6
    for k in e:
        if k - last < 1.0 / TS: continue        # one shaping event per announced step
        last = k; up = change[k] > 0; n = int(round((boost_s if up else under_s) / TS)); d[k:k + n] = boost if up else -under
    return d


def run_cycles(cases, probs, p_set=100.0, want=None, **kw):
    """cases: list of (cur, hist, rng seed). probs: name -> function(X) or None. Returns metrics per strategy, padded batch."""
    T = max(c[0][1].sum() for c in cases); t = np.arange(int(round(T * 1000)) + 1) / 1000; tp = np.arange(0, t[-1] + 1e-9, TS)
    q, ff, codes = [], {}, {}
    for cur, hist, sd in cases:
        m, nxt, X, _ = features(cur, hist, tp, np.random.default_rng(sd)); q.append(signal(*cur, t, cur[0][-1])[0])
        nm = static_speed(m, p_set); f = {"S2": nm}
        for k, g in probs.items():
            ga = isinstance(g, tuple); g, sh = g if ga else (g, None)
            y = signal(*cur, tp + HORIZON, cur[0][-1])[0] if g is None else combine(m, nxt, g(X))
            v = static_speed(y, p_set) + (transition_shape(g(X), nxt - m, *sh) if ga else 0)
            f[k], c = validate(np.clip(v, N_MIN, N_MAX), 0 * nm, nm); codes.setdefault(k, []).append(c)
        for k, v in f.items(): ff.setdefault(k, []).append(np.repeat(v, 10)[:len(t)])
    q = np.array(q); out = {k: simulate(q, np.array(v), p_set=p_set, kp=KP, ki=KI, **kw) for k, v in ff.items() if want is None or k in want}
    return t, out, codes


def cases_nominal(R, jitter, seed, levels=(25, 50, 25), durs=(5, 10, 5)):
    rng = np.random.default_rng(seed); L, D = np.array(levels, float), np.array(durs, float)
    return [(realise(L, D, rng, jitter), history(L, D, rng, jitter), seed * 1000 + r) for r in range(R)]


def cases_recipes(R, seed, jitter=(0.0, 0.15)):
    rng = np.random.default_rng(seed); out = []
    for r in range(R):
        L, D = random_recipe(rng); j = rng.uniform(*jitter); out.append((realise(L, D, rng, j), history(L, D, rng, j), seed * 1000 + r))
    return out


def load():
    with open(MODEL, "rb") as f: return pickle.load(f)


def chosen():
    d = load(); m = d["model"]; thr = d["threshold"]
    return lambda X: (m.predict_proba(X)[:, 1] > 0.5).astype(float) if thr else m.predict_proba(X)[:, 1]


def run():
    A, V, Te = dataset(1, 300), dataset(3, 80), dataset(4, 80)
    ms = {"Random Forest": RandomForestClassifier(100, min_samples_leaf=50, random_state=42, n_jobs=-1),
          "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=.05, subsample=.85, colsample_bytree=.85, random_state=42, n_jobs=2),
          "Multilayer perceptron (32-32)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 32), early_stopping=True, max_iter=200, random_state=42))}
    for m in ms.values(): m.fit(A[0], A[1])
    pr = {}
    for k, m in ms.items():
        pr[k + " | probability"] = lambda X, m=m: m.predict_proba(X)[:, 1]
        pr[k + " | threshold"] = lambda X, m=m: (m.predict_proba(X)[:, 1] > .5).astype(float)
    _, o, _ = run_cycles(cases_recipes(40, 31), pr)
    sel = pd.DataFrame([[k, metrics(v)["p_rmse"].mean()] for k, v in o.items()], columns=["forecaster", "validation_closed_loop_pressure_RMSE_bar"])
    write(sel.round(4), "T05_forecaster_selection")
    lat = {}
    for k, m in ms.items():
        m.predict_proba(V[0][:1]); ts = []
        for _ in range(1000):
            t0 = time.perf_counter(); m.predict_proba(V[0][:1]); ts.append((time.perf_counter() - t0) * 1e3)
        lat[k] = (np.median(ts), np.percentile(ts, 95))
    write(pd.DataFrame([[k, *v] for k, v in lat.items()], columns=["forecaster", "latency_median_ms", "latency_p95_ms"]).round(3), "T05_forecaster_latency")
    # A forecast must be finished well inside the 10 ms PLC sample: models slower than 5 ms are not eligible.
    ok = sel.forecaster.map(lambda f: f != "S2" and lat[f.split(" | ")[0]][0] < 5.0)
    b = sel[ok].sort_values("validation_closed_loop_pressure_RMSE_bar").iloc[0].forecaster; nm, md = b.split(" | ")
    with open(MODEL, "wb") as f: pickle.dump({"model": ms[nm], "name": nm, "threshold": md == "threshold"}, f)
    rows = []; X, y, fut, rid, m, nxt = Te; rm = lambda e: float(np.sqrt(np.mean(e**2)))
    P = {"Persistence (used by S2)": 0 * y, "Repeat rule": repeat_rule(X)} | {k: q.predict_proba(X)[:, 1] for k, q in ms.items()}
    for k, p in P.items(): rows.append([k, rm(combine(m, nxt, p) - fut), float(np.mean((p - y) ** 2))])
    T = pd.DataFrame(rows, columns=["forecaster", "demand_RMSE_L_min", "Brier_score"]); write(T.round(4), "T05_forecaster_test")
    write(pd.DataFrame([["train", 300, len(A[1])], ["validation", 80, len(V[1])], ["test", 80, len(Te[1])]], columns=["partition", "recipes", "rows"]), "T05_forecaster_partitions")
    return sel, b, T


if __name__ == "__main__":
    for x in run(): print(x)
