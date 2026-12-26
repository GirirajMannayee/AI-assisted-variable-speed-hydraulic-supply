"""Monte Carlo uncertainty at the 150 bar, 50 L/min design duty (N = 20,000, seed 7) with a closed energy balance (C3).
Manuscript Sections 2.8 and 3.2, Tables 6 and 7, Figure 7. Shaft power is torque x speed and electrical input is shaft
power / (motor x drive efficiency) in every draw, so shaft power can never exceed electrical input."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from plant import *
N = 20000


def run():
    r = np.random.default_rng(7)
    vd = r.normal(40, .4, N); kl = np.maximum(r.normal(.04, .008, N), 0); a = np.maximum(r.normal(.05, .025, N), 0)
    em = r.normal(.926, .005, N); ev = r.normal(.97, .005, N); p = r.normal(150, 1.25, N); Q = r.normal(50, .5, N); dl = r.uniform(2, 8, N)
    pp = p + dl; n = speed_for(Q, pp, kl, vd)
    d = pd.DataFrame({"Vd_cm3_rev": vd, "k_leak": kl, "torque_loss_prop": a, "eta_motor": em, "eta_VFD": ev, "pressure_bar": p,
                      "flow_L_min": Q, "line_loss_bar": dl, "hydraulic_kW": p * Q / 600, "required_speed_rpm": n,
                      "torque_Nm": pump_torque(n, pp, vd=vd, a=a), "shaft_kW": shaft_power(n, pp, vd=vd, a=a)})
    d["electrical_kW"] = d.shaft_kW / (em * ev); d["flow_margin_L_min"] = pump_flow(1500, pp, kl, vd) - Q
    d["motor_loading_pct"] = 100 * d.shaft_kW / P_MOTOR
    write(d.round(5), "F07_monte_carlo_samples_20000")
    outs = ["hydraulic_kW", "shaft_kW", "electrical_kW", "torque_Nm", "required_speed_rpm", "flow_margin_L_min", "motor_loading_pct"]
    s = pd.DataFrame({"output": outs, "median": [d[o].median() for o in outs], "p5": [d[o].quantile(.05) for o in outs], "p95": [d[o].quantile(.95) for o in outs]})
    write(s.round(2), "T07_monte_carlo_summary")
    pr = {"flow margin > 0 at 1,500 rpm (%)": (d.flow_margin_L_min > 0).mean() * 100, "torque > 120.2 N·m (%)": (d.torque_Nm > TAU_MOTOR).mean() * 100,
          "shaft power > 18.5 kW (%)": (d.shaft_kW > P_MOTOR).mean() * 100, "samples with shaft power > electrical input": int((d.shaft_kW > d.electrical_kW).sum()),
          "samples with hydraulic > shaft power": int((d.hydraulic_kW > d.shaft_kW).sum())}
    write(pd.DataFrame(pr.items(), columns=["check", "value"]).round(3), "T07_monte_carlo_checks")
    style(); lab = ["Hydraulic power (kW)", "Shaft power (kW)", "Electrical input (kW)", "Pump torque (N·m)", "Required speed (rpm)", "Flow margin at 1,500 rpm (L/min)"]
    fig, axs = plt.subplots(2, 3, figsize=(7.09, 4.4))
    for x, o, l, L in zip(axs.ravel(), outs, lab, "ABCDEF"):
        x.hist(d[o], bins=60, color="#56B4E9", edgecolor="#2b6f99", lw=.3); x.axvline(d[o].median(), color="k")
        [x.axvline(d[o].quantile(q), color="k", ls="--", lw=1) for q in (.05, .95)]
        if o == "flow_margin_L_min": x.axvline(0, color="#D55E00", lw=1.4)
        if o == "shaft_kW": x.axvline(P_MOTOR, color="#D55E00", lw=1.4)
        x.set_xlabel(l); x.set_ylabel("Count"); letter(x, L, dx=-0.25)
    fig.tight_layout(); save(fig, "F07_monte_carlo_histograms"); return s, pr


if __name__ == "__main__":
    print(run())
