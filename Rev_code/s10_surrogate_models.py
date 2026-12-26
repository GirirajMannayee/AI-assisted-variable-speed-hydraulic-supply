"""Synthetic-data surrogate study: Random Forest, XGBoost and multilayer perceptron power surrogates.
Manuscript: Sections 2.7 and 3.7, Table 5, Table 12, Figure 12 (evidence class C4).

Generator: 600 scenarios x 40 samples; set-point 50-150 bar, demand 10-50 L/min, oil 30-70 degC, load 20-100 %, line
loss 2-8 bar. The speed supplies the demand plus the pump leakage k_L(T) with a 2-15 % margin, and the target is the
electrical input of the loss chain in plant.py plus Gaussian noise (0.12 kW; 1.2 bar on pressure). Load is unused."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from common import *
from plant import *

FEATURES = ["pressure_setpoint_bar", "pressure_P1_bar", "actuator_flow_L_min", "pump_speed_rpm",
            "oil_temp_C", "load_pct", "line_drop_bar"]
TARGET = "electrical_power_kW"


def leak_T(T):
    return np.interp(T, [30, 50, 70], [K_L_T[30], K_L_T[50], K_L_T[70]])


def generate(seed=42, n_scen=600, n_samp=40):
    rng = np.random.default_rng(seed); rows = []
    for s in range(n_scen):
        p = rng.uniform(50, 150); Q0 = rng.uniform(10, 50); T = rng.uniform(30, 70)
        load = rng.uniform(20, 100); dp = rng.uniform(2, 8)
        k = np.arange(n_samp)
        Q = np.clip(Q0 * (1 + 0.08 * np.sin(2 * np.pi * k / n_samp + rng.uniform(0, 2 * np.pi))), 10, 50)
        margin = rng.uniform(0.02, 0.15, n_samp); kl = leak_T(T)
        n = np.clip(speed_for(Q * (1 + margin), p + dp, kl=kl), 300, 1500)
        Qp = pump_flow(n, p + dp, kl=kl); P = electrical_power(n, p + dp)
        rows.append(pd.DataFrame({"scenario_id": f"S{s+1:03d}", "sample": k + 1, "pressure_setpoint_bar": p,
                                  "pressure_P1_bar": p + rng.normal(0, 1.2, n_samp), "actuator_flow_L_min": Q,
                                  "pump_speed_rpm": n, "oil_temp_C": T, "load_pct": load, "line_drop_bar": dp,
                                  "pump_flow_L_min": Qp, TARGET: P + rng.normal(0, 0.12, n_samp)}))
    df = pd.concat(rows, ignore_index=True)
    ids = np.array(df.scenario_id.unique(), dtype=object); rng2 = np.random.default_rng(42); rng2.shuffle(ids)
    part = {i: "train" for i in ids[:420]} | {i: "validation" for i in ids[420:510]} | {i: "test" for i in ids[510:]}
    df["partition"] = df.scenario_id.map(part)
    return df


def latency(model, x, reps=1000):
    """Median and 95th percentile of single-row calls after one warm-up call (time.perf_counter)."""
    model.predict(x); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); model.predict(x); ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def run():
    df = generate(); write(df.round(5), "F12_surrogate_dataset_24000")
    tr, va, te = (df[df.partition == k] for k in ("train", "validation", "test"))
    Xtr, ytr, Xva, yva, Xte, yte = tr[FEATURES], tr[TARGET], va[FEATURES], va[TARGET], te[FEATURES], te[TARGET]
    # Hyperparameter search: every candidate is trained on the training scenarios and ranked by validation RMSE only.
    rf = lambda leaf, feat: RandomForestRegressor(n_estimators=300, min_samples_leaf=leaf, max_features=feat, random_state=42, n_jobs=-1)
    xg = lambda n, d, lr: XGBRegressor(n_estimators=n, max_depth=d, learning_rate=lr, subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=4)
    ml = lambda h, a: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=h, alpha=a, early_stopping=True, max_iter=1000, random_state=42))
    GRID = {"Random Forest": (rf, [dict(leaf=l, feat=f) for l in (1, 3, 5, 10) for f in (1.0, 0.5)]),
            "XGBoost": (xg, [dict(n=n, d=d, lr=lr) for n in (200, 400, 800) for d in (3, 5, 7) for lr in (0.04, 0.1)]),
            "Multilayer perceptron": (ml, [dict(h=h, a=a) for h in ((32, 32), (64, 64), (128, 64)) for a in (1e-4, 1e-2)])}
    models, log = {}, []
    for name, (make, cand) in GRID.items():
        best = (np.inf, None)
        for c in cand:
            m = make(**c).fit(Xtr, ytr); e = float(np.sqrt(mean_squared_error(yva, m.predict(Xva)))); log.append([name, "; ".join(f"{k}={v}" for k, v in c.items()), e])
            if e < best[0]: best = (e, m)
        models[name] = best[1]
    log = pd.DataFrame(log, columns=["model", "setting", "validation_RMSE_kW"]); log["selected"] = log.groupby("model").validation_RMSE_kW.transform("min") == log.validation_RMSE_kW
    write(log.round(5), "S42_hyperparameter_search")
    rows, preds = [], {"scenario_id": te.scenario_id.values, "reference_kW": yte.values}
    for name, m in models.items():
        p = m.predict(Xte); pv = m.predict(Xva); preds[name] = p
        rows.append([name, r2_score(yte, p), np.sqrt(mean_squared_error(yte, p)), mean_absolute_error(yte, p),
                     float(np.mean(p - yte)), r2_score(yva, pv), *latency(m, Xte.iloc[:1])])
    # Simple baselines without tuning
    x1 = lambda d: ((d.pressure_setpoint_bar + d.line_drop_bar) * d.pump_speed_rpm).values
    phys = lambda d: np.column_stack([x1(d), d.pump_speed_rpm, d.pump_speed_rpm ** 2])           # terms of Equations 2 and 3
    c1 = (x1(tr) * ytr).sum() / (x1(tr) ** 2).sum(); c3 = np.linalg.lstsq(phys(tr) / phys(tr).max(0), ytr, rcond=None)[0] / phys(tr).max(0)
    lin = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ytr)
    for name in ("Linear regression, 7 features", "One coefficient, (p + dp) n", "Three coefficients, loss-model terms", "Mean predictor (reference)"):
        pt = lambda full, X: {"Li": lambda: lin.predict(X), "On": lambda: c1 * x1(full), "Th": lambda: phys(full) @ c3, "Me": lambda: np.full(len(full), ytr.mean())}[name[:2]]()
        q, v = pt(te, Xte), pt(va, Xva); rows.append([name, r2_score(yte, q), np.sqrt(mean_squared_error(yte, q)), mean_absolute_error(yte, q), float(np.mean(q - yte)), r2_score(yva, v), np.nan, np.nan])
    M = pd.DataFrame(rows, columns=["model", "test_R2", "RMSE_kW", "MAE_kW", "bias_kW", "validation_R2", "latency_median_ms", "latency_p95_ms"])
    write(M.round(6), "T12_surrogate_metrics")
    write(pd.DataFrame(preds).round(5), "F12_test_predictions")
    pi = permutation_importance(models["XGBoost"], Xte, yte, n_repeats=10, random_state=42, scoring="r2")
    PI = pd.DataFrame({"feature": FEATURES, "importance_mean_dR2": pi.importances_mean,
                       "importance_sd": pi.importances_std}).sort_values("importance_mean_dR2", ascending=False)
    write(PI.round(4), "F12_permutation_importance_xgboost")
    import pickle; pickle.dump(models["Multilayer perceptron"], open(DATA / "power_surrogate_mlp.pkl", "wb"))
    sizes = pd.DataFrame({"partition": ["train", "validation", "test"],
                          "scenarios": [tr.scenario_id.nunique(), va.scenario_id.nunique(), te.scenario_id.nunique()],
                          "rows": [len(tr), len(va), len(te)]})
    write(sizes, "T05_surrogate_partitions")
    assert not (set(tr.scenario_id) & set(te.scenario_id)) and not (set(va.scenario_id) & set(te.scenario_id))

    style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.09, 2.6), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    p = preds["XGBoost"]; lim = [min(yte.min(), p.min()), max(yte.max(), p.max())]
    a.scatter(yte, p, s=3, alpha=.35, color=COL["XGB"], lw=0); a.plot(lim, lim, "k--", lw=.8)
    a.set_xlabel("Reference power (kW)"); a.set_ylabel("Predicted power (kW)")
    a.text(.04, .92, f"R² = {r2_score(yte, p):.4f}", transform=a.transAxes, fontsize=8)
    b.hist(p - yte, bins=50, color=COL["XGB"], edgecolor="k", lw=.3); b.set_xlabel("Residual (kW)"); b.set_ylabel("Count")
    NM = {"pump_speed_rpm": "Pump speed", "pressure_setpoint_bar": "Pressure set-point", "actuator_flow_L_min": "Actuator flow", "pressure_P1_bar": "Pressure P1", "line_drop_bar": "Line drop", "oil_temp_C": "Oil temperature", "load_pct": "Load (unused)"}
    c.barh(PI.feature.map(NM)[::-1], PI.importance_mean_dR2[::-1], xerr=PI.importance_sd[::-1], color=COL["S1"], edgecolor="k", lw=.5)
    c.set_xlabel("Drop in R²")
    for ax, L in zip((a, b, c), "ABC"): letter(ax, L, dx=-0.3 if L != "C" else -0.75)
    fig.tight_layout(); save(fig, "F12_xgboost_surrogate")

    fig, axs = plt.subplots(1, 3, figsize=(7.09, 2.5), sharex=True, sharey=True)
    for ax, (name, key), L in zip(axs, [("Random Forest", "RF"), ("XGBoost", "XGB"), ("Multilayer perceptron", "MLP")], "ABC"):
        ax.scatter(yte, preds[name], s=3, alpha=.35, color=COL[key], lw=0); ax.plot(lim, lim, "k--", lw=.8)
        ax.set_title(name.split(" (")[0]); ax.set_xlabel("Reference power (kW)"); letter(ax, L, dx=-0.15, dy=1.08)
        ax.text(.04, .88, f"R² = {r2_score(yte, preds[name]):.4f}", transform=ax.transAxes, fontsize=8)
    axs[0].set_ylabel("Predicted power (kW)"); fig.tight_layout(); save(fig, "R08_surrogate_parity_all_models")
    return M, PI


if __name__ == "__main__":
    for d in run(): print(d.to_string())
