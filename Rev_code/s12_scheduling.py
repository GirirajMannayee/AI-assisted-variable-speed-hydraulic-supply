"""Static and dynamic pump-speed scheduling with a genetic algorithm (GA) and independent checks (C2).
Manuscript Sections 2.6 and 3.6, Table 11, Figure 11; Supplementary Figure S36.
A  Static: three speeds, 25/50/25 L/min over 5/10/5 s at 100 bar, pump leakage and valve/line leakage included.
B  Verification of static schedules in the transient model, open loop and with the PI trim.
C  Dynamic: timing and shape of the speed transitions, evaluated in the transient model (no closed-form optimum)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle, time, numpy as np, pandas as pd
from scipy.optimize import differential_evolution
from common import *
from plant import *
from s06_demand_forecaster import KP, KI
QD, DT, PB = np.array([25., 50., 25.]), np.array([5., 10., 5.]), 100.0
W_EXC, W_RAMP = 1e-5, 1e-9


def energy(n, power=electrical_power):
    n = np.atleast_2d(n); return (power(n, PB) * DT).sum(1) / 3600


def static_objective(n, power=electrical_power):
    n = np.atleast_2d(n); x = pump_flow(n, PB) - valve_leak(PB) - QD; d = np.maximum(-x, 0)
    J = energy(n, power) + W_EXC * np.maximum(x, 0).sum(1) + W_RAMP * (np.diff(n, axis=1) ** 2).sum(1)
    return np.where(d.sum(1) > 1e-9, 1 + d.sum(1), J)


def ga(f, lo, hi, seed=42, pop=80, gens=180, elite=8, sd=.035, pc=.9, pm=.3):
    """Real-coded GA with tournament selection, arithmetic crossover, Gaussian mutation (SD as a share of the range)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); r = np.random.default_rng(seed); X = r.uniform(lo, hi, (pop, len(lo))); F = f(X); h = []
    for g in range(gens):
        o = np.argsort(F, kind="stable"); X, F = X[o], F[o]; h.append(F[0])
        pick = lambda: X[min(r.integers(0, pop, 2))]
        K = [x.copy() for x in X[:elite]]
        while len(K) < pop:
            a, b = pick(), pick(); l = r.random(); c = l * a + (1 - l) * b if r.random() < pc else a.copy()
            m = r.random(len(lo)) < pm; c[m] += r.normal(0, 1, m.sum()) * (sd * (hi - lo))[m]; K.append(np.clip(c, lo, hi))
        K = np.array(K); X = K; F = np.concatenate([F[:elite], f(K[elite:])])
    i = np.argmin(F); h.append(F[i]); return X[i], np.array(h)


def pso(f, lo, hi, seed=42, sw=80, it=180):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); r = np.random.default_rng(seed); X = r.uniform(lo, hi, (sw, len(lo))); V = 0 * X; P = X.copy(); fP = f(P); h = []
    for _ in range(it):
        g = P[np.argmin(fP)]; a, b = r.random((2, *X.shape)); V = .72 * V + 1.49 * a * (P - X) + 1.49 * b * (g - X); X = np.clip(X + V, lo, hi)
        F = f(X); k = F < fP; P[k], fP[k] = X[k], F[k]; h.append(fP.min())
    return P[np.argmin(fP)], np.array(h)


t = np.arange(20001) / 1000; QT = np.where(t < 5, 25., np.where(t < 15, 50., 25.)); NS = static_speed(QD, PB)
LO, HI = [0, 0, .02, 0, 0, .02], [.3, 119, .4, .3, 250, .4]
VARS = ["lead_up_s", "boost_rpm", "boost_duration_s", "lead_down_s", "undershoot_rpm", "undershoot_duration_s"]


def shape(X):
    """Speed schedule: step up lead_up early with a boost, step down lead_down early with an undershoot."""
    X = np.atleast_2d(X); u, b, bd, d, c, cd = [X[:, i:i + 1] for i in range(6)]; T = t[None]
    n = np.where(T < 5 - u, NS[0], np.where(T < 15 - d, NS[1], NS[2]))
    return np.clip(n + b * ((T >= 5 - u) & (T < 5 - u + bd)) - c * ((T >= 15 - d) & (T < 15 - d + cd)), N_MIN, N_MAX)


def dyn_eval(X, **k): return metrics(simulate(QT, shape(X), kp=KP, ki=KI, **k))


E_REF = [None]


def dyn_objective(X):
    """Equation 7, normalized: energy / flow-matched energy + 100 x mean squared relative pressure error.
    Hard constraints: pressure within 15 % of the set-point (85-115 bar) and at least 99.8 % of the demanded volume."""
    m = dyn_eval(X); g = np.maximum(m["p_max"] - 115, 0) / 100 + np.maximum(85 - m["p_min"], 0) / 100 + np.maximum(99.8 - m["delivered_pct"], 0) / 100
    return np.where(g > 0, 10 + g, m["energy_kWh"] / E_REF[0] + 100 * (m["p_rmse"] / PB) ** 2)


def run():
    lo, hi = [N_MIN] * 3, [N_MAX] * 3; ng, hg = ga(static_objective, lo, hi); np_, hp = pso(static_objective, lo, hi); hd = []
    rd = differential_evolution(lambda x: static_objective(x)[0], list(zip(lo, hi)), seed=42, popsize=27, maxiter=180, tol=0, polish=False, callback=lambda x, convergence=None: hd.append(static_objective(x)[0]))
    # objective is separable up to the small ramp term: exhaustive 2 rpm grid over all three speeds
    gr = np.arange(N_MIN, N_MAX + 1, 2.); best = (9, None)
    for a in gr:
        B, C = np.meshgrid(gr, gr, indexing="ij"); X = np.column_stack([np.full(B.size, a), B.ravel(), C.ravel()]); F = static_objective(X); k = F.argmin()
        if F[k] < best[0]: best = (F[k], X[k])
    sur = pickle.load(open(DATA / "power_surrogate_mlp.pkl", "rb"))
    def psur(n, p):
        n = np.asarray(n, float); q = pump_flow(n.ravel(), p); z = np.ones(n.size)
        return sur.predict(pd.DataFrame(np.column_stack([p * z, p * z, q, n.ravel(), 50 * z, 60 * z, 0 * z + 5]), columns=sur.feature_names_in_)).reshape(n.shape)
    ns, _ = ga(lambda X: static_objective(X, psur), lo, hi)
    rows = []; Ec, Ei = energy([1500.] * 3)[0], energy(NS)[0]
    for k, n in {"Constant 1,500 rpm": [1500.] * 3, "Analytical flow-matched": NS, "GA": ng, "Differential evolution": rd.x, "Particle swarm": np_, "Grid search (2 rpm)": best[1],
                 "GA with surrogate power": ns, "Schedule of the original submission": [695., 1389., 695.]}.items():
        n = np.asarray(n); x = pump_flow(n, PB) - valve_leak(PB); rows.append([k, *n, *pump_flow(n, PB), *x, (x - QD).min(), 1000 * energy(n)[0], 100 * (energy(n)[0] / Ec - 1), 100 * (energy(n)[0] / Ei - 1)])
    A = pd.DataFrame(rows, columns=["schedule", "n1", "n2", "n3", "qp1", "qp2", "qp3", "net1", "net2", "net3", "min_margin", "energy_Wh", "vs_constant_pct", "vs_analytical_pct"]); write(A.round(4), "T11_static_schedules")
    write(pd.DataFrame({"generation": np.arange(1, 182), "GA": hg, "PSO": np.append(hp, hp[-1]), "DE": np.append(hd, [hd[-1]] * (181 - len(hd)))[:181]}).round(8), "S36_static_convergence")
    step = lambda n: np.where(t < 5, n[0], np.where(t < 15, n[1], n[2])); V = []
    for k, n in {"Analytical flow-matched": NS, "GA": ng, "Schedule of the original submission": np.array([695., 1389., 695.])}.items():
        for lab, kp, ki in (("open loop", 0, 0), ("with PI trim", KP, KI)):
            o = simulate(QT, step(n), kp=kp, ki=ki); m = metrics(o); V.append([k, lab, *[o["ql"][0][int(x * 1000)] for x in (4.9, 14.9, 19.9)], *[m[z][0] for z in ("p_min", "p_max", "p_rmse", "delivered_pct")], 1000 * m["energy_kWh"][0]])
    V = pd.DataFrame(V, columns=["schedule", "mode", "load_flow_end1", "load_flow_end2", "load_flow_end3", "p_min", "p_max", "p_rmse", "delivered_pct", "energy_Wh"]); write(V.round(4), "T11_transient_verification")
    z = [0, 0, .02, 0, 0, .02]; E_REF[0] = dyn_eval(z)["energy_kWh"][0]
    gd, hgd = ga(dyn_objective, LO, HI, pop=60, gens=80, elite=6)
    hdd = []; dd = differential_evolution(lambda X: dyn_objective(X.T), list(zip(LO, HI)), seed=42, popsize=10, maxiter=80, tol=0, polish=False, vectorized=True, updating="deferred", callback=lambda x, convergence=None: hdd.append(dyn_objective(x)[0]))
    leads = np.arange(0, .31, .01); LS_ = np.column_stack([leads, 0 * leads, 0 * leads + .02, leads, 0 * leads, 0 * leads + .02]); ml = dyn_eval(LS_); Jl = ml["energy_kWh"] / E_REF[0] + 100 * (ml["p_rmse"] / PB) ** 2; bl = LS_[Jl.argmin()]
    D = []
    for k, x in {"Analytical, no lead": z, "Analytical, best common lead": bl, "GA-shaped transitions": gd, "Differential evolution": dd.x}.items():
        for v in (5, 10, 20):
            m = dyn_eval(x, vt=v); D.append([k, v, *x, *[m[y][0] for y in ("p_min", "p_max", "p_rmse", "delivered_pct", "relief_peak")], 1000 * m["energy_kWh"][0], m["energy_kWh"][0] / E_REF[0] + 100 * (m["p_rmse"][0] / PB) ** 2])
    D = pd.DataFrame(D, columns=["schedule", "volume_L", *VARS, "p_min", "p_max", "p_rmse", "delivered_pct", "relief_peak", "energy_Wh", "objective"]); write(D.round(5), "T11_dynamic_schedules")
    write(pd.DataFrame({"generation": np.arange(1, 82), "GA": hgd, "DE": np.append(hdd, [hdd[-1]] * 81)[:81]}).round(6), "F11_dynamic_convergence")
    style(); fig, axs = plt.subplots(2, 2, figsize=(7.09, 5.2)); (a, b), (c, d) = axs
    lab = ["Constant", "Analytical", "GA", "DE", "PSO", "Grid", "GA +\nsurrogate"]; a.bar(range(7), A.energy_Wh[:7], color=[COL["S1"], "#BDBDBD", COL["GA"], COL["DE"], COL["PSO"], COL["GRID"], "#F0E442"], edgecolor="k", lw=.6)
    a.set_xticks(range(7), lab, rotation=45, ha="right"); a.set_ylabel("Static cycle energy (Wh)")
    for x, v in enumerate(A.energy_Wh[:7]): a.text(x, v + 1.2, f"{v:.1f}", ha="center", fontsize=7)
    a.set_ylim(0, 85)
    for k, x, cc, l in (("Analytical, no lead", z, "k", ":"), ("Analytical, best common lead", bl, COL["S2"], "--"), ("GA-shaped transitions", gd, COL["GA"], "-")):
        o = simulate(QT, shape(x), kp=KP, ki=KI); b.plot(t, shape(x)[0], color=cc, ls=l, label=k); c.plot(t, o["p"][0], color=cc, ls=l); d.plot(t, o["p"][0], color=cc, ls=l)
    b.set_xlim(4.6, 5.6); c.set_xlim(4.6, 5.6); d.set_xlim(14.6, 15.6); b.set_ylabel("Scheduled speed (rpm)")
    for x in (c, d): x.axhline(115, color=COL["grey"], ls=(0, (6, 2)), lw=.8); x.axhline(85, color=COL["grey"], ls=(0, (6, 2)), lw=.8); x.set_ylabel("Line pressure (bar)"); x.set_ylim(60, 118)
    for x in (b, c, d): x.set_xlabel("Time (s)")
    for x, L in zip(axs.ravel(), "ABCD"): letter(x, L)
    fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncol=3); fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, "F11_scheduling")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.09, 2.7)); S = pd.read_csv(DATA / "S36_static_convergence.csv"); G = pd.read_csv(DATA / "F11_dynamic_convergence.csv")
    for x, Z, L, yl in ((a, S, "A", (.0485, .053)), (b, G, "B", (1.0, 1.1))):
        for k, l in (("GA", "-"), ("PSO", "--"), ("DE", ":")):
            if k in Z: x.plot(Z.generation, Z[k], color=COL[k], ls=l, label=k)
        x.set_ylim(*yl); x.set_xlabel("Generation / iteration"); x.set_ylabel("Best objective (–)" if L == "B" else "Best objective (kWh-equivalent)"); x.legend(); letter(x, L)
    fig.tight_layout(); save(fig, "S36_optimizer_convergence"); return A, V, D


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for x in run(): print(x.to_string())
