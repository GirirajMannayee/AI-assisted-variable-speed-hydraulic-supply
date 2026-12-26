"""Figures 1 and 5 and the supplementary figures that depend on the revised model or circuit (C1, C3, C5, C6).
Supplementary Figures S2-S4, S6, S7, S10-S14, S21, S22, S32, S34. All curves use plant.py."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from plant import *
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
B, G, Y, R, V, W = "#DCE9F7", "#E2F2E9", "#FEF2D5", "#FBE1DB", "#EBE4F2", "#EDF1F4"
RED, BLU, NAV = "#A8201A", "#1F6FB2", "#1F3A5F"


def canvas(w, h, H): 
    fig = plt.figure(figsize=(w, h)); a = fig.add_axes([0, 0, 1, 1]); a.set_xlim(0, 100); a.set_ylim(0, H); a.axis("off"); return fig, a


def box(a, x, y, w, h, t, s, fc, fs=7.5):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.9", fc=fc, ec=NAV, lw=1.1)); n = s.count("\n") + 1 if s else 0; st = 2.75
    a.text(x + w / 2, y + h / 2 + st * n / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold")
    for i, l in enumerate(s.split("\n") if s else []): a.text(x + w / 2, y + h / 2 + st * n / 2 - st * (i + 1), l, ha="center", va="center", fontsize=fs - .4)


def ar(a, *p, c="#333333", ls="-", s=None, xy=None, ha="center"):
    a.plot(*zip(*p), color=c, lw=1.3, ls=ls, solid_capstyle="butt"); q, z = np.array(p[-1], float), np.array(p[-2], float); a.annotate("", q, q - (q - z) / np.hypot(*(q - z)) * .6, arrowprops=dict(arrowstyle="-|>", lw=1.2, color=c, shrinkA=0, shrinkB=0, mutation_scale=9))
    if s: a.text(*xy, s, fontsize=7, color=c, ha=ha, va="center")


def f01():
    fig, a = canvas(7.09, 3.1, 44); X = [2, 22, 42, 62, 82]; w = 16
    for x, t, s, c in zip(X, ["Hydraulic plant", "Sensors", "Data layer", "Learned models", "GA optimizer"], ["pump · valve\ncylinder", "p · Q · T\nn · kW", "Python checks\nfeatures", "demand forecaster\npower surrogates", "speed transitions\nhard constraints"], [B, G, Y, R, V]): box(a, x, 28, w, 13, t, s, c)
    box(a, 82, 9, w, 13, "PLC", "four checks\nS2 fallback · PI trim", W); box(a, 42, 9, w, 13, "VFD, motor, pump", "variable speed", B, 7.2); box(a, 2, 9, w, 13, "Pressure line", "industrial load", G)
    for i in range(3): ar(a, (X[i] + w, 34.5), (X[i + 1], 34.5))
    ar(a, (82, 34.5), (78, 34.5), ls="--"); ar(a, (70, 28), (70, 18.5), (82, 18.5), s="proposed\nspeed", xy=(76, 21.6)); ar(a, (30, 28), (30, 24.8), (90, 24.8), (90, 22), c=BLU, s="measured demand, P1", xy=(43, 26.3))
    ar(a, (82, 13), (58, 13), s="accepted speed", xy=(70, 14.6)); ar(a, (42, 15), (18, 15)); ar(a, (10, 22), (10, 28))
    a.text(50, 3.5, "Dashed arrow: offline tuning. Pressure relief and safety interlocks remain outside the AI path.", ha="center", fontsize=7.5, style="italic", color="#444444"); save(fig, "F01_system_architecture")


def f05():
    fig, a = canvas(7.09, 3.1, 44); X = [1.5, 21.5, 41.5, 61.5, 81.5]; w = 17
    for x, t, s in zip(X, ["Complete runs", "Grouped split", "Train models", "Select", "Freeze and test"], ["scenarios or\nmachine recipes", "surrogate 420/90/90\nforecaster 300/80/80", "Random Forest\nXGBoost · MLP", "validation\npartition only", "held-out groups\nused once"]): box(a, x, 28, w, 13, t, s, B)
    box(a, 81.5, 9, w, 13, "Metrics", "error · bias · latency\nclosed-loop pressure", G); box(a, 41.5, 9, w, 13, "Robustness", "timing variation\nunseen recipes", Y); box(a, 1.5, 9, w, 13, "Release gate", "accept · retrain\nrevert", R)
    for i in range(4): ar(a, (X[i] + w, 34.5), (X[i + 1], 34.5))
    ar(a, (90, 28), (90, 22)); ar(a, (81.5, 15.5), (58.5, 15.5)); ar(a, (41.5, 15.5), (18.5, 15.5), ls="--")
    a.text(50, 3.5, "Complete groups stay in one partition. Dashed arrow: step planned for deployment, not executed here.", ha="center", fontsize=7.5, style="italic", color="#444444"); save(fig, "F05_grouped_workflow")


def circuit_blocks(name, detail, tags=True):
    fig, a = canvas(7.09, 4.1, 58); y = 30; w = 13; X = [1, 17.8, 34.6, 51.4, 68.2, 85]; T = ["Reservoir", "Suction filter", "Gear pump", "Pressure line", "Valve PV1", "Cylinder"]
    S = ["100 L\nISO VG 46\nT1", "Δp map" if detail else "", "40 cm³/rev\n18.5 kW motor\nN1", "F1 · P1\nthen F2 · P2", "4/3\nproportional", "80/45 mm\n300 mm\nP3A · P3B"]
    if not tags: S = ["100 L\nISO VG 46", "", "40 cm³/rev\n18.5 kW motor", "", "4/3\nproportional", "80/45 mm\n300 mm"]
    for x, t, s, c in zip(X, T, S, [B, B, R, R, R, R]): box(a, x, y, w, 12, t, s, c, 7)
    for i in range(5): ar(a, (X[i] + w, y + 6), (X[i + 1], y + 6), c=BLU if i < 2 else RED)
    box(a, 45, 47, 13, 7.5, "RV2", "1.10 × set-point", Y, 7); box(a, 61, 47, 13, 7.5, "RV1", "170 bar (initial)", Y, 7)
    ar(a, (55, 42), (55, 47), c=RED); ar(a, (61, 42), (61, 44.5), (67.5, 44.5), (67.5, 47), c=RED)
    ar(a, (67.5, 54.5), (67.5, 56.5), (7.5, 56.5), (7.5, 42), c=BLU, ls="--"); ar(a, (45, 50.7), (12, 50.7), (12, 42), c=BLU, ls="--", s="regulating flow", xy=(30, 52.2)); a.text(30, 55, "safety relief flow", color=BLU, fontsize=7, ha="center", va="center")
    box(a, 64, 15, 21, 8, "Return filter", "P4" if tags else "", B, 7); ar(a, (74.7, 30), (74.7, 23), c=BLU); ar(a, (64, 19), (5, 19), (5, 30), c=BLU, s="return line", xy=(20, 20.6))
    if detail:
        box(a, 30.6, 3.5, 21, 10, "VFD and motor", "N1 speed\nM1 kW · kWh", V, 7); a.plot([41.1, 41.1], [13.5, 30], color="#333333", lw=3); a.plot([41.1, 41.1], [13.5, 30], color="w", lw=1.2); a.text(42.2, 26, "shaft", fontsize=7)
        box(a, 64, 3.5, 21, 9, "PLC supervisor", "bounded speed request", G, 7); ar(a, (64, 8), (51.6, 8), c="#12805C", ls="--", s="speed", xy=(57.8, 9.6))
    save(fig, name)


def hierarchy():
    fig, a = canvas(7.09, 4.0, 56.5); X, w = 34, 32
    for y, t, s, c in ((46, "Process demand / machine recipe", "pressure · flow · actuator motion", Y), (34.5, "AI layer (edge computer)", "demand forecast, proposed speed", V), (23, "PLC: checks and pressure control", "four checks · S2 fallback · PI trim · limits", B), (11.5, "VFD and motor", "speed control · safe-torque-off input", G), (0.8, "Pump and pressure line", "RV1 limits pressure mechanically", G)): box(a, X, y, w, 8.5, t, s, c)
    for y in (46, 34.5, 23, 11.5): ar(a, (50, y), (50, y - (3 if y > 12 else 2.2)))
    box(a, 1, 34.5, 23, 8.5, "GA (offline)", "tuned transition settings", V); ar(a, (24, 38.7), (34, 38.7), ls="--")
    box(a, 76, 9.5, 23, 14, "Hardwired protection", "E-stop · safety relay\nlevel, temperature and\npressure interlocks", R); ar(a, (76, 15.7), (66, 15.7), c=RED, s="removes\ntorque", xy=(71, 18.6))
    box(a, 1, 9.5, 23, 13, "Measured feedback", "pressure, demand,\nspeed, status", W); ar(a, (34, 5), (12.5, 5), (12.5, 9.5)); ar(a, (12.5, 22.5), (12.5, 27.2), (34, 27.2))
    a.plot([87.5, 87.5], [23.5, 29], color="#777777", ls=":", lw=1.2); ar(a, (87.5, 29), (66, 29), c="#777777", ls=":", s="status only", xy=(77, 30.6)); a.text(87.5, 6.2, "acts without the PLC\nand without the AI layer", ha="center", va="center", fontsize=7, color=RED, style="italic"); save(fig, "S33_control_hierarchy")


def scenarios():
    t = np.linspace(0, 120, 2401); tri = lambda period, hi, lo, up, rise: np.interp(np.mod(t, period), [0, up, up + rise, period - rise, period], [hi, hi, lo, lo, hi])
    D = [("A  Low load", 0 * t + 50, 0 * t + 15), ("B  Medium load", 0 * t + 100, 0 * t + 25), ("C  High load", 0 * t + 150, 0 * t + 40), ("D  Variable load", 120 + 40 * np.sin(2 * np.pi * t / 40), tri(24, 45, 15, 9, 3)), ("E  Intermittent", tri(30, 150, 50, 10, 4), tri(30, 40, 0, 10, 4))]
    fig, ax = plt.subplots(5, 2, figsize=(7.09, 7.0), sharex=True)
    for i, (n, p, q) in enumerate(D):
        a, b = ax[i]; a.plot(t, p, color=COL["S1"]); b.plot(t, q, color="#B35900"); a.axhline(150, color=RED, ls=":", lw=1.1); a.set_ylim(0, 180); a.set_yticks([0, 50, 80 if i == 3 else 100, 150] if i != 3 else [0, 80, 160]); b.set_ylim(0, 52); b.set_yticks([0, 15, 30, 45])
        a.set_ylabel(n, rotation=0, ha="right", va="center", labelpad=8)
    ax[0, 0].set_title("Pressure demand (bar)"); ax[0, 1].set_title("Flow demand (L/min)"); ax[2, 0].text(3, 163, "150 bar envelope", color=RED, fontsize=7); [x.set_xlabel("Time (s)") for x in ax[4]]; fig.tight_layout(); save(fig, "S04_load_scenarios")
    return D[3][1].min(), D[3][1].max(), D[3][2].min(), D[3][2].max()


def curves():
    p = np.linspace(0, 170, 100); n = np.linspace(500, 1500, 100); C = ["#56B4E9", "#0072B2", "#E69F00", "#D55E00"]; L = [":", "--", "-.", "-"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.09, 2.9)); m = np.linspace(100, 1500, 200); a.plot(m, np.minimum(TAU_MOTOR, P_MOTOR * 1e3 / (2 * np.pi * m / 60)), color=NAV, label="Motor capability")
    for q, c, l in zip((50, 100, 150), C, L): a.plot(n, pump_torque(n, q), color=c, ls=l, label=f"Pump, {q} bar")
    a.axvspan(100, 500, color="#F1E3C0"); a.text(300, 10, "check motor\ncooling", ha="center", fontsize=7); a.set_xlabel("Speed (rpm)"); a.set_ylabel("Torque (N·m)"); a.set_ylim(0, 140); a.set_xlim(100, 1520)
    for q, c, l in zip((600, 1050, 1400, 1500), C, L): b.plot(p, shaft_power(q, p), color=c, ls=l, label=f"{q:,} rpm")
    b.axhline(P_MOTOR, color=RED, ls=(0, (6, 2)), lw=1, label="18.5 kW rating"); b.set_xlabel("Differential pressure (bar)"); b.set_ylabel("Shaft power (kW)"); b.set_ylim(0, 21)
    for x, l in ((a, "A"), (b, "B")): letter(x, l); x.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    fig.tight_layout(); save(fig, "S06_torque_power")
    O = pd.read_csv(DATA / "S38_operating_points.csv"); fig, a = plt.subplots(figsize=(3.6, 3.1)); x = np.arange(5)
    for k, (c, h, l) in enumerate((("hydraulic_kW", "", "Hydraulic output"), ("shaft_kW", "..", "Shaft power"), ("electrical_kW", "//", "Electrical input"))): a.bar(x + .27 * (k - 1), O[c], .27, color=["#56B4E9", "#009E73", "#E69F00"][k], hatch=h, edgecolor="k", lw=.6, label=l)
    a.set_xticks(x, [f"{q.point}\n{q.pressure_bar:.0f}/{q.flow_L_min:.0f}" for q in O.itertuples()]); a.set_xlabel("Operating point (bar / L/min)"); a.set_ylabel("Power (kW)"); a.legend(); fig.tight_layout(); save(fig, "S07_operating_points")
    P, Q = np.meshgrid(np.linspace(50, 150, 101), np.linspace(10, 58, 101)); fig, a = plt.subplots(figsize=(3.6, 3.1)); cf = a.contourf(P, Q, P * Q / 600, levels=np.arange(0, 15), cmap="viridis"); cs = a.contour(P, Q, P * Q / 600, levels=[4, 8, 12], colors="w", linewidths=.9); a.clabel(cs, fmt="%d kW", fontsize=7)
    q = np.linspace(50, 150, 50); a.plot(q, pump_flow(1500, q), color="#E69F00", ls="--", lw=1.8, label="Delivery limit, 1,500 rpm"); a.plot(150, 50, "X", color="#D55E00", mec="k", ms=8, clip_on=False, label="Design duty"); a.set_xlabel("Pressure (bar)"); a.set_ylabel("Flow (L/min)"); fig.colorbar(cf, label="Hydraulic power (kW)"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.2)); fig.tight_layout(); save(fig, "S10_duty_map")
    q = np.linspace(50, 150, 60); ns = speed_for(50, q); e = electrical_power(ns, q); fig, a = plt.subplots(figsize=(3.6, 2.9)); a.plot(q, e, color=COL["S1"], label="Electrical input"); a.plot(q, e - q * 50 / 600, color="#D55E00", ls="--", label="Conversion loss"); a.plot(150, e[-1], "o", mfc="w", mec=COL["S1"]); a.annotate("17.30 kW", (150, e[-1]), (122, 11), arrowprops=dict(arrowstyle="-"), fontsize=8, va="center"); a.set_ylim(0, 20); a.set_xlabel("Pressure (bar)"); a.set_ylabel("Power (kW)"); a.legend(loc="upper left"); fig.tight_layout(); save(fig, "S11_input_and_loss")
    pe = electrical_power(1400, 150); av = pe * ETA_VFD; sh = av * ETA_MOT; hy = 12.5; f_ = [pe, av, sh, hy]; fig, a = plt.subplots(figsize=(7.09, 2.7)); a.axis("off"); a.set_xlim(-.45, 3.75); a.set_ylim(-3.6, 21)
    for i, v in enumerate(f_):
        a.add_patch(Rectangle((i - .05, 17.3 - v), .1, v, fc=[NAV, "#2B6CB0", "#2B6CB0", "#2E8B57"][i], ec="none")); a.text(i, 18, ["Electrical input", "After drive", "After motor", "Hydraulic output"][i] + f"\n{v:.2f} kW", ha="center", va="bottom", fontsize=8, fontweight="bold")
        if i < 3: a.add_patch(Polygon([(i + .05, 17.3), (i + .95, 17.3), (i + .95, 17.3 - f_[i + 1]), (i + .05, 17.3 - f_[i + 1])], fc="#BCD4EA", ec="none")); a.add_patch(Rectangle((i + .05, 17.3 - v), .45, v - f_[i + 1], fc="#E9A79E", ec="none")); a.text(i + .5, -1.7, ["Drive loss", "Motor loss", "Pump loss"][i] + f"\n{v - f_[i+1]:.2f} kW ({100*(v-f_[i+1])/pe:.1f}%)", ha="center", va="center", fontsize=8, color=RED)
    save(fig, "S12_energy_flow")
    fig, a = plt.subplots(figsize=(3.6, 2.9)); n0 = np.linspace(500, 1500, 50); a.plot(n0, VD * n0 / 1000, "k", label="Ideal")
    for q, c, l in zip((50, 100, 150), C, L): a.plot(n0, pump_flow(n0, q), color=c, ls=l, label=f"{q} bar")
    a.axhline(50, color=COL["grey"], ls=":"); a.plot(1400, 50, "o", mfc="w", mec="k"); a.annotate("1,400 rpm at 150 bar", (1400, 50), (1230, 8), arrowprops=dict(arrowstyle="-"), fontsize=7, ha="center"); a.set_ylim(0, 65); a.set_xlabel("Pump speed (rpm)"); a.set_ylabel("Delivery (L/min)"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=4, columnspacing=1, handlelength=1.6); fig.tight_layout(); save(fig, "S13_delivery_speed")
    fig, a = plt.subplots(figsize=(3.6, 2.9)); q = np.array([50, 75, 100, 125, 150]); a.plot(q, pump_torque(1500, q), "s-", color=COL["S1"], mfc="w", label="Pump, 1,500 rpm"); a.plot(q, pump_torque(600, q), "o--", color="#E69F00", mfc="w", label="Pump, 600 rpm"); a.axhline(TAU_MOTOR, color=RED, ls=(0, (6, 2)), label="Motor, 120.2 N·m"); a.set_ylim(0, 135); a.set_xlabel("Differential pressure (bar)"); a.set_ylabel("Torque (N·m)"); a.legend(loc="lower right"); fig.tight_layout(); save(fig, "S14_pump_torque")
    d = pd.read_csv(DATA / "S21_surrogate1200_test_predictions.csv"); fig, a = plt.subplots(figsize=(4, 3.4)); a.scatter(d.reference_kW, d.predicted_kW, s=12, alpha=.6, color=COL["RF"], lw=0); l = [d.reference_kW.min(), d.reference_kW.max()]; a.plot(l, l, "k--", lw=.9); a.set_xlabel("Reference power (kW)"); a.set_ylabel("Predicted power (kW)"); a.text(.05, .92, "R² = 0.9979, n = 240", transform=a.transAxes); fig.tight_layout(); save(fig, "S21_parity")
    fig, a = plt.subplots(figsize=(4, 3)); a.hist(d.residual_kW, 30, color="#56B4E9", edgecolor="k", lw=.4); a.set_xlabel("Residual (kW)"); a.set_ylabel("Count"); fig.tight_layout(); save(fig, "S22_residuals")
    fig, a = plt.subplots(figsize=(7.09, 2.8)); T = [("Sensor acquisition", 10, 20), ("PLC pressure loop and command checks", 10, 20), ("Demand forecast (edge computer)", 10, 20), ("VFD speed update", 10, 20), ("Stale-proposal limit", 50, 50), ("Communication watchdog", 50, 100)]
    for i, (s, x, y) in enumerate(T):
        (a.barh(i, y - x, left=x, height=.5, color=COL["S1"], edgecolor="k", lw=.5) if y > x else a.plot(x, i, "D", color=COL["S1"], mec="k", ms=7)); a.text(y + 3, i, f"{x}–{y} ms" if y > x else f"{x} ms", va="center", fontsize=8)
    a.set_yticks(range(len(T)), [q[0] for q in T]); a.invert_yaxis(); a.set_xlim(0, 125); a.set_xlabel("Design target (ms)"); fig.tight_layout(); save(fig, "S32_task_periods")


def run():
    style(); f01(); f05(); circuit_blocks("S02_circuit_topology", False, False); circuit_blocks("S34_instrumentation", False); circuit_blocks("S03_model_view", True); hierarchy(); r = scenarios(); curves(); return r


if __name__ == "__main__": print("Scenario D pressure and flow range:", run())
