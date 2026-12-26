"""Fairer constant-speed references: ideal relief, unloading circuit and pressure-compensated pump (C1/C2).
Manuscript Section 3.4; Supplementary Table S41. Quasi-static cycle energies with the loss model of plant.py.

Constant-speed units run at 1,500 rpm. Energies are given with the drive in the circuit (efficiency 0.97) and for a motor
connected directly to the mains, because these units need no drive.
Unloading: the 40 cm3/rev gear pump charges an accumulator between 1.0 and 1.1 x set-point (mean 1.05) and otherwise circulates at 5 bar.
Pressure-compensated: a 40 cm3/rev variable pump delivers load flow plus leakage at the set-point. Loss case A scales the
proportional torque loss with displacement; loss case B keeps it at its full-displacement value."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from plant import *
P_UNLOAD = 5.0
CYCLES = {"25-50-25 L/min, 100 bar": ([25, 50, 25], [5, 10, 5], 100.), "25-50-25 L/min, 125 bar": ([25, 50, 25], [5, 10, 5], 125.),
          "15-40-30-20 L/min, 100 bar": ([15, 40, 30, 20], [6, 4, 6, 4], 100.), "10-20-10 L/min, 100 bar": ([10, 20, 10], [5, 10, 5], 100.)}


def shaft(kind, q, p):
    w = 2 * np.pi * 1500 / 60 / 1000
    if kind == "relief": pr = 1.1 * p; s = (pump_flow(1500, pr) - q - valve_leak(pr)) / C_REL; return shaft_power(1500, pr + s / (1 + (K_L + QL1) / C_REL))
    if kind == "ideal": return shaft_power(1500, p)
    if kind == "unload":
        pm = 1.05 * p; x = (q + valve_leak(pm)) / pump_flow(1500, pm); return x * shaft_power(1500, pm) + (1 - x) * shaft_power(1500, P_UNLOAD)
    vd = 1000 * (q + valve_leak(p) + K_L * p) / 1500; ideal = 0.1 * p * vd / (2 * np.pi); prop = T_PROP * (ideal if kind == "pcA" else 0.1 * p * VD / (2 * np.pi))
    return (ideal + prop + T_COUL + T_VISC * 1500) * w


def run():
    names = {"relief": "Fixed pump, regulating valve at 1.10 x set-point (S1)", "ideal": "Fixed pump, ideal relief at set-point", "unload": "Fixed pump with accumulator and unloading valve",
             "pcA": "Pressure-compensated pump, loss case A", "pcB": "Pressure-compensated pump, loss case B"}
    rows = []
    for c, (Q, D, p) in CYCLES.items():
        Q, D = np.array(Q, float), np.array(D, float); s2 = (electrical_power(static_speed(Q, p), p) * D).sum() / 3.6
        for k, n in names.items():
            sh = sum(shaft(k, q, p) * d for q, d in zip(Q, D)) / 3.6; a, b = sh / (ETA_MOT * ETA_VFD), sh / ETA_MOT
            rows.append([c, n, a, b, s2, 100 * (1 - s2 / a), 100 * (1 - s2 / b)])
    T = pd.DataFrame(rows, columns=["cycle", "constant_speed_supply", "energy_with_drive_Wh", "energy_direct_on_line_Wh", "energy_S2_Wh", "saving_S2_vs_with_drive_pct", "saving_S2_vs_direct_on_line_pct"])
    write(T.round(3), "S41_fair_baselines"); return T


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 60); print(run().to_string())
