"""One-at-a-time sensitivity of electrical input, required speed and torque.
Manuscript: Section 3.2; Supplementary Tables S13-S14, Figure S9 (evidence class C3).
Reference: 100 bar, 30 L/min, leakage 0.04 L/min per bar (50 °C), 5 bar line loss."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from plant import *


def outputs(p=100, Q=30, kl=K_L, dl=5):
    n = speed_for(Q, p + dl, kl=kl)
    return electrical_power(n, p + dl), n, pump_torque(n, p + dl)


def run():
    ref = outputs()
    cases = [("Pressure demand", "50 / 150 bar", dict(p=50), dict(p=150)),
             ("Flow demand", "10 / 50 L/min", dict(Q=10), dict(Q=50)),
             ("Pump leakage coefficient", "0.03 / 0.05 L/min per bar", dict(kl=0.03), dict(kl=0.05)),
             ("Oil temperature via leakage", "30 / 70 °C", dict(kl=K_L_T[30]), dict(kl=K_L_T[70])),
             ("Line pressure loss", "2 / 8 bar", dict(dl=2), dict(dl=8))]
    rows = []
    for name, lv, lo, hi in cases:
        a, b = outputs(**lo), outputs(**hi)
        rows.append([name, lv, a[0], b[0], a[1], b[1], a[2], b[2]])
    df = pd.DataFrame(rows, columns=["parameter", "levels", "Pel_low_kW", "Pel_high_kW", "speed_low_rpm",
                                     "speed_high_rpm", "torque_low_Nm", "torque_high_Nm"])
    write(df.round(2), "S14_sensitivity")
    write(pd.DataFrame({"output": ["Pel_kW", "speed_rpm", "torque_Nm"], "reference": np.round(ref, 2)}),
          "S14_sensitivity_reference")

    style()
    fig, axs = plt.subplots(1, 3, figsize=(7.09, 2.8), sharey=True)
    y = np.arange(len(df))
    for a, (k, unit), r, L in zip(axs, [("Pel", "kW"), ("speed", "rpm"), ("torque", "N·m")], ref, "ABC"):
        lo = df[[c for c in df if c.startswith(k) and "low" in c][0]] - r
        hi = df[[c for c in df if c.startswith(k) and "high" in c][0]] - r
        a.barh(y - 0.18, lo, 0.36, color=COL["S1"], edgecolor="k", lw=.5, label="First level")
        a.barh(y + 0.18, hi, 0.36, color=COL["S2"], edgecolor="k", lw=.5, hatch="//", label="Second level")
        a.axvline(0, color="k", lw=.8); a.set_xlabel(f"Change from reference ({unit})")
        a.set_title({"Pel": "Electrical input", "speed": "Required speed", "torque": "Pump torque"}[k], loc="center"); letter(a, L, dx=0.0, dy=1.03)
    axs[0].set_yticks(y, df.parameter); axs[0].invert_yaxis()
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "S09_sensitivity_tornado")
    return df


if __name__ == "__main__":
    print(run())
