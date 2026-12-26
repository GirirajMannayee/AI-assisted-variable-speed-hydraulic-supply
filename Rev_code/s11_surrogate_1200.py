"""Second surrogate experiment: 1,200 independently sampled scenarios, Random Forest, grouped 80/20 holdout.
Supplementary Section S4.2, Table S24, Figures S21-S22 (evidence class C4).
Sampling ranges, seed 20261125, noise 0.015 kW and Random Forest settings follow the supplement; the power target
follows the loss chain of plant.py."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from common import *
from plant import *
from s10_surrogate_models import leak_T

FEAT = ["pressure_bar", "demand_L_min", "speed_rpm", "oil_temp_C", "load_fraction", "pump_flow_L_min"]


def run():
    rng = np.random.default_rng(20261125); N = 1200
    df = pd.DataFrame({"scenario_id": [f"R{i+1:04d}" for i in range(N)], "pressure_bar": rng.uniform(50, 150, N),
                       "demand_L_min": rng.uniform(15, 54, N), "speed_rpm": rng.uniform(500, 1500, N),
                       "oil_temp_C": rng.uniform(25, 60, N), "load_fraction": rng.uniform(0.2, 1.0, N)})
    kl = leak_T(df.oil_temp_C); df["pump_flow_L_min"] = np.maximum(pump_flow(df.speed_rpm, df.pressure_bar, kl=kl), 0)
    P = electrical_power(df.speed_rpm, df.pressure_bar)
    df["electrical_power_kW"] = P + rng.normal(0, 0.015, N)
    idx = rng.permutation(N); df["partition"] = "train"; df.loc[idx[960:], "partition"] = "test"
    write(df.round(5), "S21_surrogate1200_dataset")
    tr, te = df[df.partition == "train"], df[df.partition == "test"]
    rf = RandomForestRegressor(n_estimators=250, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1)
    rf.fit(tr[FEAT], tr.electrical_power_kW); p = rf.predict(te[FEAT]); y = te.electrical_power_kW
    M = pd.DataFrame([{"dataset": "Model-generated operating scenarios", "split": "960 train / 240 test; grouped by scenario",
                       "R2": r2_score(y, p), "RMSE_kW": np.sqrt(mean_squared_error(y, p)), "MAE_kW": mean_absolute_error(y, p)}])
    write(M.round(4), "S24_surrogate1200_metrics")
    write(pd.DataFrame({"scenario_id": te.scenario_id, "reference_kW": y, "predicted_kW": p, "residual_kW": p - y}).round(5),
          "S21_surrogate1200_test_predictions")

    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.09, 2.9))
    a.scatter(y, p, s=10, alpha=.6, color=COL["RF"]); lim = [y.min(), y.max()]; a.plot(lim, lim, "k--", lw=.8)
    a.set_xlabel("Reference model-derived power (kW)"); a.set_ylabel("Random Forest prediction (kW)")
    a.text(.04, .9, f"R² = {M.R2[0]:.4f}", transform=a.transAxes)
    b.hist(p - y, bins=30, color=COL["RF"], edgecolor="k", lw=.3); b.set_xlabel("Prediction residual (kW)"); b.set_ylabel("Frequency")
    letter(a, "A"); letter(b, "B"); fig.tight_layout(); save(fig, "S21_S22_surrogate1200")
    return M


if __name__ == "__main__":
    print(run())
