"""Design-point, cylinder, torque, delivery and electrical-input tables (C1).
Manuscript Section 3.1; Supplementary Tables S17-S20 and S38. All power values follow the loss chain of plant.py."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from plant import *


def run():
    pts = pd.DataFrame({"point": list("ABCDE"), "pressure_bar": [50, 75, 100, 125, 150], "flow_L_min": [15, 20, 30, 40, 50]})
    p, q = pts.pressure_bar, pts.flow_L_min
    pts["speed_rpm"] = speed_for(q, p); pts["hydraulic_kW"] = p * q / 600
    pts["shaft_kW"] = shaft_power(pts.speed_rpm, p); pts["electrical_kW"] = electrical_power(pts.speed_rpm, p)
    pts["loss_kW"] = pts.electrical_kW - pts.hydraulic_kW; pts["chain_efficiency"] = pts.hydraulic_kW / pts.electrical_kW
    write(pts.round(3), "S38_operating_points")
    A = np.pi / 4 * BORE**2; Ar = A - np.pi / 4 * ROD**2; qq = 50 / 60000
    write(pd.DataFrame([["Cap-end piston area", A, "m2"], ["Rod-side annular area", Ar, "m2"],
        ["Extension force at 150 bar", 150e5 * A / 1e3, "kN"], ["Retraction force at 150 bar", 150e5 * Ar / 1e3, "kN"],
        ["Extension velocity at 50 L/min", qq / A * 1e3, "mm/s"], ["Retraction velocity at 50 L/min", qq / Ar * 1e3, "mm/s"],
        ["Ideal 300 mm extension time at 50 L/min", STROKE / (qq / A), "s"]], columns=["parameter", "value", "unit"]), "S17_cylinder")
    dp = np.array([50, 75, 100, 125, 150]); t = pump_torque(1500, dp)
    write(pd.DataFrame({"diff_pressure_bar": dp, "torque_at_1500rpm_Nm": t, "share_of_motor_torque_pct": 100 * t / TAU_MOTOR}).round(2), "S18_pump_torque")
    n = np.array([600, 825, 1050, 1275, 1500])
    write(pd.DataFrame({"speed_rpm": n, "delivery_50bar": pump_flow(n, 50), "delivery_100bar": pump_flow(n, 100), "delivery_150bar": pump_flow(n, 150)}).round(2), "S19_pump_delivery")
    rows = []
    for em in (0.90, 0.926, 0.942):
        for ev in (0.95, 0.97):
            pe = electrical_power(1400, 150, eta_mot=em, eta_vfd=ev); rows.append([em, ev, pe, 12.5 / pe])
    write(pd.DataFrame(rows, columns=["eta_motor", "eta_VFD", "electrical_kW", "chain_efficiency"]).round(3), "S20_electrical_sensitivity")
    k = 40 * .1 / (2 * np.pi) * 1.05; nd = speed_for(50, 150)
    s = {"hydraulic (kW)": 12.5, "speed (rpm)": nd, "eta_v": 50 / (VD * nd / 1000), "eta_hm": 150 * 4 / (2 * np.pi) / pump_torque(nd, 150),
         "torque (N·m)": pump_torque(nd, 150), "shaft (kW)": shaft_power(nd, 150), "electrical (kW)": electrical_power(nd, 150),
         "loss (kW)": electrical_power(nd, 150) - 12.5, "chain efficiency": 12.5 / electrical_power(nd, 150),
         "delivery at 1500 rpm (L/min)": pump_flow(1500, 150), "motor loading (%)": 100 * shaft_power(nd, 150) / P_MOTOR,
         "motor torque (N·m)": TAU_MOTOR, "pressure at torque limit, 1470 rpm (bar)": (TAU_MOTOR - 1.5 - .003 * 1470) / k}
    write(pd.DataFrame(s.items(), columns=["quantity", "value"]).round(3), "design_point_summary")
    return pts, s


if __name__ == "__main__":
    print(run())
