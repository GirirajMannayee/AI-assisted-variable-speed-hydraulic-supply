"""Transient comparison of S1, S2, S3 (learned forecast) and a perfect-forecast bound (C2).
Manuscript Section 3.3, Table 8, Figures 8 and 9. Same demand cycles, plant, gains and supervisor in every VFD case."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from common import *
from plant import *
from s06_demand_forecaster import run_cycles, cases_nominal, cases_recipes, chosen
from demand import repeat_rule
R = 50
NAMES = {"S1": "S1", "S2": "S2", "S3": "S3", "RULE": "Repeat rule", "ORA": "Perfect forecast", "S3GA": "S3 + GA"}


def summary(M):
    rows = []
    for k in next(iter(M.values())):
        rows.append([k] + [f(M[s][k]) for s in M for f in (np.mean, lambda v: np.std(v, ddof=1))])
    return pd.DataFrame(rows, columns=["metric"] + [f"{s}_{x}" for s in M for x in ("mean", "sd")])


def run():
    ga = pd.read_csv(DATA / "T11_dynamic_schedules.csv").set_index(["schedule", "volume_L"]).loc[("GA-shaped transitions", 5)]
    sh = tuple(ga[["boost_rpm", "boost_duration_s", "undershoot_rpm", "undershoot_duration_s"]])
    pr = {"S3": chosen(), "S3GA": (chosen(), sh), "RULE": repeat_rule, "ORA": None}
    t, o, codes = run_cycles(cases_nominal(R, 0.05, 101), pr)
    o = {"S1": simulate(o["S2"]["qreq"], np.zeros((1, len(t))), mode="s1")} | o
    M = {k: metrics(v) for k, v in o.items()}; S = summary(M); E1 = M["S1"]["energy_kWh"]
    S.loc[len(S)] = ["reduction_vs_S1_pct"] + [x for s in M for x in (100 * np.mean(1 - M[s]["energy_kWh"] / E1), 100 * np.std(1 - M[s]["energy_kWh"] / E1, ddof=1))]
    write(S.round(6), "T08_transient_metrics")
    rows = []
    for s in ("S3", "S3GA", "RULE", "ORA"):
        for k in ("energy_kWh", "Wh_per_L", "p_rmse", "p_min", "delivered_pct"):
            d = M[s][k] - M["S2"][k]; ci = stats.t.interval(.95, R - 1, d.mean(), stats.sem(d))
            rows.append([s, k, d.mean(), *ci, 100 * d.mean() / M["S2"][k].mean()])
    write(pd.DataFrame(rows, columns=["strategy", "metric", "mean_difference_vs_S2", "ci95_low", "ci95_high", "pct_of_S2"]).round(6), "T08_paired_differences")
    write(pd.DataFrame({"code": range(6), "meaning": ["accepted", "range", "stale", "jump", "implausible", "re-arming"], **{k: np.bincount(np.concatenate(codes[k]), minlength=6) for k in ("S3", "S3GA")}}), "T08_supervisor_codes_normal_operation")
    for s in ("S1", "S2", "S3"):
        r = o[s]; write(pd.DataFrame({"time_s": t, "demand_L_min": r["qreq"][0], "load_flow_L_min": r["ql"][0], "pressure_bar": r["p"][0], "speed_cmd_rpm": r["cmd"][0],
            "speed_rpm": r["n"][0], "pump_flow_L_min": r["qp"][0], "relief_flow_L_min": r["qr"][0], "electrical_kW": r["pel"][0]}).iloc[::10].round(5), f"F08_transient_timeseries_{s}")
    jr = []
    for j in (0, .02, .05, .08, .10, .15, .20):
        tt, oo, _ = run_cycles(cases_nominal(R, j, 202), pr)
        for s, v in oo.items():
            m = metrics(v); jr.append([j, s, m["p_rmse"].mean(), m["p_rmse"].std(ddof=1), m["p_min"].mean(), m["energy_kWh"].mean(), m["Wh_per_L"].mean(), m["delivered_pct"].mean()])
    J = pd.DataFrame(jr, columns=["jitter_s", "strategy", "p_rmse_mean", "p_rmse_sd", "p_min_mean", "energy_mean", "Wh_per_L_mean", "delivered_pct_mean"]); write(J.round(6), "F09_jitter_sweep")
    _, ot, _ = run_cycles(cases_recipes(60, 41), pr); q = ot["S2"]["qreq"]; ot["S1"] = simulate(q, np.zeros((1, q.shape[1])), mode="s1")
    MT = {k: metrics(v) for k, v in ot.items()}; U = summary(MT); write(U.round(6), "F09_unseen_recipes")
    d = MT["S3"]["p_rmse"] - MT["S2"]["p_rmse"]; e = 100 * (MT["S3"]["energy_kWh"] / MT["S2"]["energy_kWh"] - 1); rr = MT["S3"]["p_rmse"] - MT["RULE"]["p_rmse"]
    ci = lambda x: [x.mean(), *stats.t.interval(.95, len(x) - 1, x.mean(), stats.sem(x))]
    write(pd.DataFrame([["S3-S2 pressure RMSE (bar)", *ci(d)], ["S3-S2 energy (%)", *ci(e)], ["S3-rule pressure RMSE (bar)", *ci(rr)],
                        ["S2 saving vs S1 (%)", *ci(100 * (1 - MT["S2"]["energy_kWh"] / MT["S1"]["energy_kWh"]))]], columns=["quantity", "mean", "ci95_low", "ci95_high"]).round(5), "F09_unseen_recipes_paired")
    style()
    fig, axs = plt.subplots(3, 2, figsize=(7.09, 7.6)); (a, b), (c, d), (e, f) = axs
    for s in ("S1", "S2", "S3"):
        r = o[s]; kw = dict(color=COL[s], ls=LS[s], label=s); a.plot(t, r["p"][0], **kw); c.plot(t, r["n"][0], **kw); d.plot(t, r["pel"][0], **kw)
        if s != "S1": b.plot(t, r["p"][0], **kw)
        e.plot(t, np.concatenate([[0], np.cumsum((r["pel"][0][1:] + r["pel"][0][:-1]) / 2 * .001)]) / 3600 * 1000, **kw)
    b.plot(t, o["ORA"]["p"][0], color=COL["ORA"], ls=":", label="Perfect forecast")
    ts = t[np.argmax(o["S2"]["qreq"][0] > 40)]; b.set_xlim(ts - .3, ts + .9)
    for x in (a, b): x.axhline(100, color=COL["grey"], ls=":", lw=.9); x.axhline(110, color=COL["grey"], ls=(0, (6, 2)), lw=.9); x.set_ylabel("Line pressure (bar)")
    c.set_ylabel("Pump speed (rpm)"); d.set_ylabel("Electrical input (kW)"); e.set_ylabel("Cumulative energy (Wh)")
    for x in (a, c, d, e): x.set_xlim(0, t[-1])
    for x in (a, b, c, d, e): x.set_xlabel("Time (s)")
    a.set_ylim(50, 130); a.legend(ncol=3, loc="lower center"); b.legend(loc="lower right"); K = ["S1", "S2", "S3", "ORA"]
    y = [1000 * M[k]["energy_kWh"].mean() for k in K]; f.bar(range(4), y, yerr=[1000 * M[k]["energy_kWh"].std(ddof=1) for k in K], color=[COL[k] for k in K], edgecolor="k", lw=.8, width=.6, capsize=3)
    for x, v in enumerate(y): f.text(x, v + 2.5, f"{v:.1f}", ha="center", fontsize=8)
    f.set_xticks(range(4), ["S1", "S2", "S3", "Perfect\nforecast"]); f.set_ylabel("Cycle energy (Wh)"); f.set_ylim(0, 1.2 * max(y))
    for x, L in zip(axs.ravel(), "ABCDEF"): letter(x, L, dx=-0.2)
    fig.tight_layout(); save(fig, "F08_transient_benchmark")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.09, 2.7)); sty = {"S2": ("S2", "--", "o"), "S3": ("S3", "-", "s"), "S3GA": ("PSO", "-", "v"), "RULE": ("RF", "-.", "^"), "ORA": ("ORA", ":", "d")}
    for s, (cc, l, mk) in sty.items():
        z = J[J.strategy == s]; a.plot(z.jitter_s, z.p_rmse_mean, color=COL[cc], ls=l, marker=mk, ms=4, label=NAMES[s]); b.plot(z.jitter_s, z.p_min_mean, color=COL[cc], ls=l, marker=mk, ms=4)
        if s != "S2":
            z2 = J[J.strategy == "S2"]; c.plot(z.jitter_s, 100 * (z.energy_mean.values / z2.energy_mean.values - 1), color=COL[cc], ls=l, marker=mk, ms=4)
    c.axhline(0, color=COL["S2"], ls="--"); a.set_ylabel("Pressure RMSE (bar)"); b.set_ylabel("Minimum pressure (bar)"); c.set_ylabel("Energy change vs S2 (%)"); c.set_ylim(-1, 1)
    for x, L in zip((a, b, c), "ABC"): x.set_xlabel("Cycle-timing jitter, SD (s)"); letter(x, L, dx=-0.28)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=5, columnspacing=1.0, handletextpad=.4, bbox_to_anchor=(.5, -.01)); fig.tight_layout(rect=(0, .08, 1, 1)); save(fig, "F09_forecast_value")
    return S, J, U


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    for x in run(): print(x.to_string())
