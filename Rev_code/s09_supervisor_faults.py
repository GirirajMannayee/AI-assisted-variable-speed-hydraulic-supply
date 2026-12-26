"""Fault injection into the forecast-based proposal with and without the PLC supervisor (C2).
Manuscript Section 3.5, Table 10, Figure 10. The proposals come from the trained forecaster; faults overwrite them."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from plant import *
from demand import *
from supervisor import validate
from s06_demand_forecaster import chosen, cases_nominal, KP, KI


def run():
    cur, hist, sd = cases_nominal(1, 0.0, 7)[0]; cur = (np.array([25., 50., 25.]), np.array([5., 10., 5.])); hist = [cur] * HISTORY
    t = np.arange(20001) / 1000; tp = np.arange(2001) * TS; q = signal(*cur, t, 25.)[0]
    m, nxt, X, _ = features(cur, hist, tp, np.random.default_rng(sd)); nm = static_speed(m, 100.); g = np.clip(static_speed(combine(m, nxt, chosen()(X)), 100.), N_MIN, N_MAX)
    age0 = np.full(len(tp), .01); w = (tp >= 8) & (tp < 11); F = {"None (healthy proposals)": (g.copy(), age0.copy(), None)}
    x = g.copy(); x[w] = 3000.; F["Out-of-range command (3,000 rpm), 8-11 s"] = (x, age0.copy(), 8.)
    x = g.copy(); x[w] = np.nan; F["Invalid number (NaN), 8-11 s"] = (x, age0.copy(), 8.)
    x = g.copy(); a = age0.copy(); k = tp >= 4; x[k] = g[np.argmax(k)]; a[k] = .01 + tp[k] - 4; F["Frozen proposal from 4 s"] = (x, a, 4.)
    d = int(.5 / TS); x = np.concatenate([np.full(d, g[0]), g[:-d]]); F["Proposal delayed by 0.5 s"] = (x, np.full(len(tp), .5), 0.)
    x = g.copy(); x[w] = static_speed(25., 100.); F["Plausible but wrong (25 L/min forecast), 8-11 s"] = (x, age0.copy(), 8.)
    x = g.copy(); x[w] += 300 * np.sign(np.sin(2 * np.pi * 1.0 * (tp[w] - 8) + 1e-9)); x = np.clip(x, N_MIN, N_MAX); F["Oscillating proposal (+/-300 rpm, 1 Hz), 8-11 s"] = (x, age0.copy(), 8.)
    # Out-of-domain input: the real step to 50 L/min comes 1 s later than in the five learned cycles
    late = (np.array([25., 50., 25.]), np.array([6., 9., 5.])); ql = signal(*late, t, 25.)[0]; ml_, nx, Xl, _ = features(late, hist, tp, np.random.default_rng(sd)); nl = static_speed(ml_, 100.)
    F["Out-of-domain cycle: step 1 s later than learned"] = (np.clip(static_speed(combine(ml_, nx, chosen()(Xl)), 100.), N_MIN, N_MAX), age0.copy(), 5.)
    z = F["Out-of-domain cycle: step 1 s later than learned"]; F["Out-of-domain cycle: step 1 s later than learned"] = (z[0], z[1], float(tp[np.argmax((np.abs(z[0] - nl) > 100) & (tp > 4))]))
    # Sensor fault: the measured demand stays at 25 L/min from 4 s, for the forecaster, S2 and the plausibility check alike
    ms = np.where(tp >= 4, 25., m); ns_ = static_speed(ms, 100.); F["Demand sensor stuck at 25 L/min from 4 s"] = (np.clip(static_speed(combine(ms, nxt, chosen()(X)), 100.), N_MIN, N_MAX), age0.copy(), 4.)
    rows, tr = [], {}; up = lambda v: np.repeat(v, 10)[:len(t)]
    base = simulate(q, up(nm), kp=KP, ki=KI); mb = metrics(base); rows.append(["S2 reference (no AI)", "-", np.nan, *[mb[k][0] for k in ("p_min", "p_max", "p_rmse", "delivered_pct", "energy_kWh")]])
    b2 = metrics(simulate(q, up(ns_), kp=KP, ki=KI)); rows.append(["S2 with demand sensor stuck at 25 L/min (no AI)", "-", np.nan, *[b2[k][0] for k in ("p_min", "p_max", "p_rmse", "delivered_pct", "energy_kWh")]])
    b3 = metrics(simulate(ql, up(nl), kp=KP, ki=KI)); rows.append(["S2 with the late step (no AI)", "-", np.nan, *[b3[k][0] for k in ("p_min", "p_max", "p_rmse", "delivered_pct", "energy_kWh")]])
    for nme, (x, a, tf) in F.items():
        nm_ = nl if nme.startswith("Out-of-domain") else (ns_ if nme.startswith("Demand sensor") else nm); q_ = ql if nme.startswith("Out-of-domain") else q
        ok, c = validate(x, a, nm_); bad = np.where(np.isfinite(x), np.clip(np.nan_to_num(x), N_MIN, N_MAX), N_MIN)
        r = simulate(q_, np.array([up(bad), up(ok)]), kp=KP, ki=KI); M = metrics(r); tr[nme] = r
        i = np.where((c > 0) & (tp >= (tf or 0)))[0]; det = tp[i[0]] - tf if tf is not None and len(i) else np.nan
        for j, s in enumerate(("off", "on")): rows.append([nme, s, det if j else np.nan, *[M[k][j] for k in ("p_min", "p_max", "p_rmse", "delivered_pct", "energy_kWh")]])
        if nme.startswith("Plausible"): write(pd.DataFrame({"time_s": tp, "proposal_rpm": x, "measured_demand_speed_rpm": nm, "accepted_rpm": ok, "code": c}).round(3), "F10_supervisor_log")
    T = pd.DataFrame(rows, columns=["fault", "supervisor", "detection_s", "p_min", "p_max", "p_rmse", "delivered_pct", "energy_kWh"]); write(T.round(5), "T10_supervisor_faults")
    style(); fig, axs = plt.subplots(2, 3, figsize=(7.09, 4.3), sharey="row")
    for j, (k, tl, xl) in enumerate([("Out-of-range command (3,000 rpm), 8-11 s", "Out-of-range command", (7, 13)), ("Frozen proposal from 4 s", "Frozen proposal", (3.5, 8)), ("Plausible but wrong (25 L/min forecast), 8-11 s", "Plausible but wrong", (7, 13))]):
        r = tr[k]
        for i, (lb, cc, l) in enumerate([("Supervisor off", "#D55E00", "--"), ("Supervisor on", COL["S3"], "-")]):
            axs[0, j].plot(t, r["cmd"][i], color=cc, ls=l, label=lb); axs[1, j].plot(t, r["p"][i], color=cc, ls=l)
        axs[0, j].plot(t, base["cmd"][0], color="k", ls=":", lw=1, label="S2 reference"); axs[1, j].plot(t, base["p"][0], color="k", ls=":", lw=1)
        axs[0, j].set_title(tl); axs[1, j].axhline(110, color=COL["grey"], ls=(0, (6, 2)), lw=.8); axs[1, j].set_xlabel("Time (s)")
        for i in (0, 1): axs[i, j].set_xlim(*xl); letter(axs[i, j], "ABCDEF"[3 * i + j], dx=-0.12 if j else -0.3)
    axs[0, 0].set_ylabel("Speed command (rpm)"); axs[1, 0].set_ylabel("Line pressure (bar)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3); fig.tight_layout(rect=(0, .06, 1, 1)); save(fig, "F10_supervisor_faults"); return T


if __name__ == "__main__":
    print(run().to_string())
