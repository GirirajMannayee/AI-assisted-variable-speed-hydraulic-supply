"""Sensitivity of the saving and of the pressure error to set-point, duty, line volume, leakage and relief setting (C2).
Manuscript Section 3.4, Table 9; Supplementary Tables S39 and S40."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from plant import *
from s06_demand_forecaster import run_cycles, cases_nominal, chosen, KP, KI


def old_model(vol, reserve, kp, ki, clamp, dt=1e-4):
    """Model of the ORIGINAL submission with the pressurized volume made explicit (kept to document the correction)."""
    G = 1.4e9 / (vol * 1e-3) / 6e9; N = int(20 / dt) + 1; t = np.arange(N) * dt; Q = np.where(t < 5, 25., np.where(t < 15, 50., 25.))
    p, I, n = 100., 0., 1000.; P = np.empty(N); pe = np.empty(N)
    for k in range(N):
        e = 100 - p; u = min(max((Q[k] + reserve) / .036 + kp * e + ki * I, 500), 1500); I = min(max(I + e * dt, -clamp), clamp); n += dt / .12 * (u - n)
        ev = min(max(.92 - .00045 * max(p - 50, 0) - .00004 * abs(n - 1000), .78), .94); q = .04 * n * ev
        p += dt * G * (q - Q[k] - .8 - .004 * p - 4 * max(p - 110, 0)); P[k] = p; pe[k] = p * q / 510 + .35 * (n / 1500) ** 2
    return np.trapezoid(pe, t) / 3600, np.sqrt(np.mean((P - 100) ** 2)), P.min()


def run():
    A = ((25, 50, 25), (5, 10, 5)); B = ((15, 40, 30, 20), (6, 4, 6, 4)); g = {"S3": chosen()}; rows = []
    cases = [("Baseline", A, 100, {}), ("Set-point 75 bar", A, 75, {}), ("Set-point 125 bar", A, 125, {}), ("Duty B (15-40-30-20 L/min)", B, 100, {}),
             ("Duty B at 125 bar", B, 125, {}), ("Volume 10 L", A, 100, dict(vt=10)), ("Volume 20 L", A, 100, dict(vt=20)), ("Bulk modulus 0.7 GPa", A, 100, dict(beta=.7e9)),
             ("Pump leakage +25%", A, 100, dict(kl=.05)), ("Pump leakage -25%", A, 100, dict(kl=.03))]
    for nm, (L, D), ps, kw in cases:
        t, o, _ = run_cycles(cases_nominal(20, .05, 303, L, D), g, p_set=ps, **kw)
        o = {"S1": simulate(o["S2"]["qreq"], np.zeros((1, len(t))), p_set=ps, mode="s1", **kw)} | o; m = {k: metrics(v) for k, v in o.items()}
        E = {k: v["energy_kWh"].mean() for k, v in m.items()}
        rows.append([nm] + [1000 * E[k] for k in ("S1", "S2", "S3")] + [m[k]["Wh_per_L"].mean() for k in ("S1", "S2", "S3")] + [100 * (1 - E["S2"] / E["S1"]), 100 * (1 - E["S3"] / E["S1"]), 100 * (E["S3"] / E["S2"] - 1),
                    m["S2"]["p_rmse"].mean(), m["S3"]["p_rmse"].mean(), m["S2"]["p_min"].mean(), m["S3"]["p_min"].mean(), m["S2"]["delivered_pct"].mean(), m["S3"]["delivered_pct"].mean()])
    T = pd.DataFrame(rows, columns=["case", "E_S1_Wh", "E_S2_Wh", "E_S3_Wh", "e_S1", "e_S2", "e_S3", "saving_S2_pct", "saving_S3_pct", "S3_vs_S2_pct", "rmse_S2", "rmse_S3", "pmin_S2", "pmin_S3", "del_S2", "del_S3"])
    write(T.round(4), "T09_sensitivity")
    tt = np.arange(20001) / 1000; q = np.where(tt < 5, 25., np.where(tt < 15, 50., 25.)); z = 0 * tt; r2 = []
    E2 = metrics(simulate(q, static_speed(q, 100), kp=KP, ki=KI))["energy_kWh"][0]
    for pr in (100, 105, 110, 120, 140, 170):
        m = metrics(simulate(q, z, mode="s1", p_reg=1e9 if pr == 170 else pr))
        r2.append([pr, m["p_max"][0], 1000 * m["energy_kWh"][0], m["relief_mean"][0], 100 * (1 - E2 / m["energy_kWh"][0]), m["pel_peak"][0], m["pel_peak"][0] * ETA_MOT * ETA_VFD])
    U = pd.DataFrame(r2, columns=["relief_setting_bar", "S1_max_pressure_bar", "S1_energy_Wh", "S1_mean_relief_flow", "S2_saving_pct", "S1_peak_electrical_kW", "S1_peak_shaft_kW"]); write(U.round(3), "S39_relief_setting")
    r3 = []
    for v in (1944.4, 20, 10, 5):
        a = old_model(v, 3, 10, 3, 100); b = old_model(v, 2.5, 5, 1.5, 60); r3.append([v, 1.4e9 / (v * 1e-3) / 6e9, *a, *b])
    a = old_model(1944.4, 2.5, 10, 3, 100); r3.append(["1944.4, S2 with reserve 2.5", .12, *a, *[np.nan] * 3])
    W = pd.DataFrame(r3, columns=["volume_L", "gain", "S2_E", "S2_rmse", "S2_pmin", "S3_E", "S3_rmse", "S3_pmin"]); write(W.round(5), "S40_original_model_check")
    return T, U, W


if __name__ == "__main__":
    for x in run(): print(x.to_string())
