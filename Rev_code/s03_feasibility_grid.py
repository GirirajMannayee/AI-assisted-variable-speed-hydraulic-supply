"""Full-factorial feasibility screening (5,625 combinations per strategy).
Manuscript: Section 2.8 and 3.2, Figure 6; Supplementary Tables S9-S10 (evidence class C3)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import itertools, numpy as np, pandas as pd
from common import *
from plant import *

LEVELS = {"pressure_bar": [50, 75, 100, 125, 150], "flow_L_min": [10, 20, 30, 40, 50],
          "speed_rpm": [600, 825, 1050, 1275, 1500], "oil_temp_C": [30, 50, 70],
          "load_pct": [20, 40, 60, 80, 100], "line_loss_bar": [2, 5, 8]}


def classify(r):
    if r.delivered_L_min < r.flow_L_min or r.pump_pressure_bar > 160 or r.torque_Nm > TAU_MOTOR or r.shaft_kW > P_MOTOR:
        return "infeasible"
    m = r.flow_margin
    return "tight" if m < 0.10 else ("adequate" if m <= 0.30 else "oversupplied")


def run():
    df = pd.DataFrame(list(itertools.product(*LEVELS.values())), columns=list(LEVELS))
    df["k_leak"] = df.oil_temp_C.map(K_L_T); df["pump_pressure_bar"] = df.pressure_bar + df.line_loss_bar
    df["delivered_L_min"] = pump_flow(df.speed_rpm, df.pump_pressure_bar, kl=df.k_leak)
    df["flow_margin"] = (df.delivered_L_min - df.flow_L_min) / df.flow_L_min
    df["torque_Nm"] = pump_torque(df.speed_rpm, df.pump_pressure_bar); df["shaft_kW"] = shaft_power(df.speed_rpm, df.pump_pressure_bar)
    df["flow_ok"] = df.delivered_L_min >= df.flow_L_min
    df["pressure_ok"] = df.pump_pressure_bar <= 160
    df["torque_ok"] = (df.torque_Nm <= TAU_MOTOR) & (df.shaft_kW <= P_MOTOR)
    df["class"] = df.apply(classify, axis=1)
    write(df.round(4), "F06_feasibility_grid_5625")
    s = df["class"].value_counts().reindex(["infeasible", "tight", "adequate", "oversupplied"])
    summ = pd.DataFrame({"class": s.index, "count": s.values, "share_pct": (100 * s / len(df)).round(1).values})
    write(summ, "S10_feasibility_summary")
    bytemp = df.groupby(["oil_temp_C", "class"]).size().unstack()[["infeasible", "tight", "adequate", "oversupplied"]]
    write(bytemp.reset_index(), "S10_feasibility_by_temperature")
    byp = df.groupby(["pressure_bar", "class"]).size().unstack(fill_value=0)[["infeasible", "tight", "adequate", "oversupplied"]]
    write(byp.reset_index(), "S10_feasibility_by_pressure")
    write(pd.DataFrame({"constraint": ["flow", "pressure", "torque or shaft power"],
                        "violations": [(~df.flow_ok).sum(), (~df.pressure_ok).sum(), (~df.torque_ok).sum()]}),
          "S10_constraint_violations")

    style()
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    cols = ["#BDBDBD", "#E69F00", "#56B4E9", "#0072B2"]
    fig, axs = plt.subplots(2, 3, figsize=(7.09, 5.0), sharey=True, sharex=True)
    sp, fl = LEVELS["speed_rpm"], LEVELS["flow_L_min"]
    for r, P in enumerate((50, 150)):
        for c, T in enumerate((30, 50, 70)):
            a = axs[r, c]
            M = np.array([[(pump_flow(s_, P + 5, kl=K_L_T[T]) - Q) / Q for s_ in sp] for Q in fl])
            C = np.where(M < 0, 0, np.where(M < 0.1, 1, np.where(M <= 0.3, 2, 3)))
            a.imshow(C, cmap=ListedColormap(cols), vmin=-0.5, vmax=3.5, origin="lower", aspect="auto")
            for i in range(5):
                for j in range(5):
                    if C[i, j] == 0:
                        a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", edgecolor="#9A9A9A", lw=0))
                    a.text(j, i, f"{M[i, j]*100:+.0f}%", ha="center", va="center", fontsize=7, color="w" if C[i, j] == 3 else "k",
                           bbox=dict(fc="#BDBDBD", ec="none", pad=0.6) if C[i, j] == 0 else None)
            a.set_xticks(range(5), sp); a.set_yticks(range(5), fl)
            if r: a.set_xlabel("Pump speed (rpm)")
            a.set_title(f"{P} bar, oil {T} °C"); a.tick_params(top=False, right=False); letter(a, "ABCDEF"[3 * r + c], dx=-0.1, dy=1.04)
    axs = axs[:, 0]
    [a.set_ylabel("Demanded flow (L/min)") for a in axs]
    fig.legend(handles=[Patch(facecolor=c, edgecolor="k", lw=.5, label=l) for c, l in
                        zip(cols, ["Infeasible (<0%)", "Tight (0–10%)", "Adequate (10–30%)", "Oversupplied (>30%)"])],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, "F06_feasibility_maps")
    return summ


if __name__ == "__main__":
    print(run())
