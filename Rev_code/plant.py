"""Single plant model used by every script of revision 1.

Units: pressure bar, flow L/min, speed rpm, torque N·m, power kW, energy kWh, volume L.
The pump loss model, the electrical chain, the line compressibility and the relief valves are defined here
once, so that sizing, uncertainty analysis, scheduling, surrogate data and transients share the same physics.
"""
import numpy as np

VD = 40.0            # pump displacement, cm3/rev
K_L = 0.04           # laminar pump leakage, L/min per bar (eta_v = 0.90 at 150 bar, 1,500 rpm)
T_PROP, T_COUL, T_VISC = 0.05, 1.5, 0.003   # proportional (-), Coulomb (N·m), viscous (N·m/rpm) torque loss
ETA_MOT, ETA_VFD = 0.926, 0.97              # IE3-class motor at rated load; assumed drive efficiency
P_MOTOR, N_RATED = 18.5, 1470.0
TAU_MOTOR = P_MOTOR * 1e3 / (2 * np.pi * N_RATED / 60)
N_MIN, N_MAX, TAU_DRIVE = 500.0, 1500.0, 0.12
BETA_E, V_T = 1.4e9, 5.0                    # effective bulk modulus (Pa), pressurized volume (L)
QL0, QL1 = 0.8, 0.004                       # valve and line leakage, L/min and L/min per bar
C_REL = 4.0                                 # relief conductance, L/min per bar
P_SAFETY = 170.0                            # RV1 safety relief, bar
REG_RATIO = 1.10                            # RV2 pressure-regulating valve cracks at 1.10 x set-point


def pressure_gain(beta=BETA_E, vt=V_T):
    """dp/dt in bar/s per L/min of net flow (Equation 4)."""
    return beta / (vt * 1e-3) / 60000.0 / 1e5


def pump_flow(n, p, kl=K_L, vd=VD):
    return vd * n / 1000.0 - kl * p


def speed_for(q, p, kl=K_L, vd=VD):
    return 1000.0 * (q + kl * p) / vd


def pump_torque(n, p, vd=VD, a=T_PROP, b=T_COUL, c=T_VISC):
    return p * vd * 0.1 / (2 * np.pi) * (1 + a) + b + c * n


def shaft_power(n, p, **k):
    return pump_torque(n, p, **k) * 2 * np.pi * n / 60 / 1000


def electrical_power(n, p, eta_mot=ETA_MOT, eta_vfd=ETA_VFD, **k):
    return shaft_power(n, p, **k) / (eta_mot * eta_vfd)


def valve_leak(p):
    return QL0 + QL1 * p


def static_speed(q, p):
    """Analytical flow-matched speed, including pump, valve and line leakage."""
    return speed_for(q + valve_leak(p), p)


def simulate(qreq, nff, p_set=100.0, kp=2.0, ki=8.0, trim=250.0, mode="vfd", beta=BETA_E, vt=V_T,
             p_reg=None, p_safety=P_SAFETY, kl=K_L, dt=1e-3, ctrl=10, n0=None, trace=False, imposed=False):
    """Batch simulation. qreq (B, N) is the demanded load flow and nff (B, N) the feedforward speed, both on the
    dt grid. All other arguments are scalars or (B,) arrays. The controller runs every `ctrl` steps (10 ms) and
    is held between samples. The pressure equation is solved implicitly for the relief and leakage terms.
    Load: pressure-compensated valve, Q_load = Q_req min[1, (p/p_set)^0.5]; imposed=True gives a pure flow sink."""
    qreq = np.atleast_2d(qreq); nff = np.atleast_2d(nff)
    B = max(len(qreq), len(nff), *[np.size(x) for x in (p_set, kp, ki, trim, beta, vt, kl, p_safety)],
            1 if p_reg is None else np.size(p_reg)); N = qreq.shape[1]
    f = lambda x: np.broadcast_to(np.asarray(x, float), (B,)).copy()
    qreq = np.broadcast_to(qreq, (B, N)); nff = np.broadcast_to(nff, (B, N))
    ps, kp, ki, trim, kl, psf = map(f, (p_set, kp, ki, trim, kl, p_safety))
    prg = f(REG_RATIO * ps if p_reg is None else p_reg); G = pressure_gain(f(beta), f(vt))
    p = ps.copy(); I = np.zeros(B); n = f(static_speed(qreq[:, 0], ps) if n0 is None else n0); cmd = n.copy()
    keys = ("p", "n", "qp", "ql", "qr", "pel", "cmd"); out = {k: np.empty((B, N)) for k in keys}
    for k in range(N):
        if mode == "s1":
            cmd[:] = N_MAX
        elif k % ctrl == 0:
            e = ps - p; u = nff[:, k] + np.clip(kp * e + I, -trim, trim); cmd = np.clip(u, N_MIN, N_MAX)
            free = (u == cmd) | (np.sign(e) != np.sign(u - cmd))        # conditional anti-windup
            I = np.where(free, np.clip(I + ki * e * dt * ctrl, -trim, trim), I)
        n = n + dt / TAU_DRIVE * (cmd - n)
        ql = qreq[:, k] if imposed else qreq[:, k] * np.minimum(1.0, np.sqrt(np.maximum(p, 0) / ps))
        s2 = p > prg; s1 = p > psf
        num = p + dt * G * (VD * n / 1000 - ql - QL0 + C_REL * (prg * s2 + psf * s1))
        p = num / (1 + dt * G * (kl + QL1 + C_REL * (s2.astype(float) + s1)))
        p = np.maximum(p, 0.0)
        out["p"][:, k] = p; out["n"][:, k] = n; out["qp"][:, k] = VD * n / 1000 - kl * p; out["ql"][:, k] = ql
        out["qr"][:, k] = C_REL * (np.maximum(p - prg, 0) + np.maximum(p - psf, 0))
        out["pel"][:, k] = electrical_power(n, p); out["cmd"][:, k] = cmd
    out["qreq"] = qreq; out["dt"] = dt; out["ps"] = ps
    return out


def metrics(o):
    dt, ps = o["dt"], o["ps"][:, None]; T = (o["p"].shape[1] - 1) * dt
    tz = lambda x: np.trapezoid(x, dx=dt, axis=1)
    E = tz(o["pel"]) / 3600; Vd = tz(np.minimum(o["ql"], o["qreq"])) / 60; Vr = tz(o["qreq"]) / 60
    return dict(energy_kWh=E, delivered_L=Vd, delivered_pct=100 * Vd / Vr, Wh_per_L=1000 * E / Vd,
                p_max=o["p"].max(1), p_min=o["p"].min(1), p_rmse=np.sqrt(tz((o["p"] - ps) ** 2) / T),
                settle_s=(np.abs(o["p"] - ps) > 0.05 * ps).sum(1) * dt,
                deficit_s=((o["qreq"] - o["ql"]) > 0.5).sum(1) * dt, n_peak=o["n"].max(1),
                relief_mean=tz(o["qr"]) / T, relief_peak=o["qr"].max(1), pel_peak=o["pel"].max(1))
