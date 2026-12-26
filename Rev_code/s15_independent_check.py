"""Independent check of the transient model: a second implementation of Equations 1-6 and 8 (explicit midpoint, 0.02 ms).
It imports nothing from plant.py. Noise-free nominal cycle; compared with plant.simulate (C2)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math, numpy as np, pandas as pd


def second_model(mode, lead=0.0, V=5.0, dt=2e-5, T=20.0, ps=100.0):
    G = 1.4e9 / (V * 1e-3) / 6e9; dem = lambda t: 25.0 if t < 5 else (50.0 if t < 15 else 25.0); leak = lambda p: 0.8 + 0.004 * p
    ff = lambda q: 1000 * (q + leak(ps) + 0.04 * ps) / 40
    f = lambda p, n, q: G * (0.04 * n - 0.04 * p - q * min(1, math.sqrt(max(p, 0) / ps)) - leak(p) - 4 * max(p - 110, 0) - 4 * max(p - 170, 0))
    p, n, I = ps, ff(25.0), 0.0; cmd = n; E = S = 0.0; lo = hi = p; nc = round(0.01 / dt); N = round(T / dt)
    for k in range(N):
        t = k * dt; q = dem(t)
        if mode == "s1": cmd = 1500.0
        elif k % nc == 0:
            e = ps - p; u = ff(dem(t + lead)) + max(-250, min(250, 4 * e + I)); cmd = max(500, min(1500, u))
            if u == cmd or e * (u - cmd) < 0: I = max(-250, min(250, I + 10 * e * 0.01))
        nm = n + dt / 2 * (cmd - n) / .12; pm = p + dt / 2 * f(p, n, q); n += dt * (cmd - nm) / .12; p = max(p + dt * f(pm, nm, q), 0)
        E += 2 * math.pi * n * (1.05 * 0.1 * p * 40 / (2 * math.pi) + 1.5 + 0.003 * n) / 60000 / (0.926 * 0.97) * dt; S += (p - ps) ** 2 * dt; lo, hi = min(lo, p), max(hi, p)
    return [E / 3.6, math.sqrt(S / T), lo, hi]


def run():
    import plant as P; from common import write
    t = np.arange(20001) / 1000; Q = lambda s: np.where(s < 5, 25., np.where(s < 15, 50., 25.)); rows = []
    for nm, md, l in (("S1", "s1", 0.0), ("S2", "vfd", 0.0), ("Perfect 0.10 s lead", "vfd", 0.1)):
        m = P.metrics(P.simulate(Q(t), P.static_speed(Q(t + l), 100), kp=4, ki=10, mode=md)); a = [1000 * m["energy_kWh"][0], m["p_rmse"][0], m["p_min"][0], m["p_max"][0]]
        for k, x, y in zip(("energy_Wh", "pressure_RMSE_bar", "min_pressure_bar", "max_pressure_bar"), a, second_model(md, l)): rows.append([nm, k, x, y, y - x])
    d = pd.DataFrame(rows, columns=["case", "metric", "repository_model", "independent_model", "difference"]); write(d.round(4), "S07_independent_check"); return d


if __name__ == "__main__": print(run().to_string())
