"""Parametric pump loss model and efficiency maps.
Manuscript: Section 2.3, Figure 3; Supplementary Table S12 (evidence class C3).
Laminar leakage 0.04 L/min per bar; torque loss = 5% proportional + 1.5 N·m Coulomb + 0.003 N·m/rpm viscous."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from plant import VD, K_L


def model(n, p):
    q_th = VD * n / 1000
    q = q_th - K_L * p
    ev = q / q_th
    t_id = p * 1e5 * VD * 1e-6 / (2 * np.pi)
    t = t_id * 1.05 + 1.5 + 0.003 * n
    em = t_id / t
    P = t * 2 * np.pi * n / 60 / 1000
    return ev, em, q, t, P


def run():
    rows = []
    for p in (50, 100, 150):
        for n in (600, 1050, 1500):
            ev, em, q, t, P = model(n, p)
            rows.append([p, n, ev, em, ev * em, q, t, P])
    tab = pd.DataFrame(rows, columns=["pressure_bar", "speed_rpm", "eta_v", "eta_m", "eta_v_x_eta_m",
                                      "delivered_L_min", "shaft_torque_Nm", "shaft_power_kW"])
    write(tab.round(3), "S12_pump_efficiency_points")

    n = np.linspace(500, 1500, 51); p = np.linspace(20, 160, 36)
    N, P_ = np.meshgrid(n, p); ev, em, q, t, Psh = model(N, P_)
    grid = pd.DataFrame({"speed_rpm": N.ravel(), "pressure_bar": P_.ravel(), "eta_v": ev.ravel(),
                         "eta_m": em.ravel(), "eta_pump": (ev * em).ravel()})
    write(grid.round(4), "F03_pump_efficiency_grid")

    style()
    n = np.linspace(500, 1500, 201); p = np.linspace(20, 160, 201)
    N, P_ = np.meshgrid(n, p); ev, em, *_ = model(N, P_)
    fig, axs = plt.subplots(1, 3, figsize=(7.09, 2.6), sharey=True)
    lv = np.arange(0.5, 1.001, 0.025)
    for a, Z, tt, L in zip(axs, [ev, em, ev * em], ["Volumetric", "Mechanical", "Overall pump"], "ABC"):
        cf = a.contourf(N, P_, Z, levels=lv, cmap="viridis")
        cs = a.contour(N, P_, Z, levels=np.arange(0.6, 1.0, 0.05), colors="w", linewidths=0.6)
        a.clabel(cs, fmt="%.2f", fontsize=7)
        a.plot(1500, 150, "o", ms=6, mfc="#E69F00", mec="k", clip_on=False, zorder=5)
        a.set_title(f"{tt} efficiency"); a.set_xlabel("Pump speed (rpm)"); letter(a, L, dx=-0.08, dy=1.08)
    axs[0].set_ylabel("Differential pressure (bar)")
    fig.subplots_adjust(wspace=0.08, right=0.88, bottom=0.18)
    cax = fig.add_axes([0.90, 0.18, 0.015, 0.68]); fig.colorbar(cf, cax=cax).set_label("Efficiency (–)")
    save(fig, "F03_pump_efficiency_maps")
    return tab


if __name__ == "__main__":
    print(run())
