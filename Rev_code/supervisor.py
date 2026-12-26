"""Deterministic command validation executed by the PLC layer (Section 2.4, Table 5).

A forecast-based proposal is accepted only if it is finite and in range, fresh, not changing faster than the demand
envelope allows, and plausible against the measured demand. Any failed check returns the feedforward to
the measured-demand value of S2. The proposal is accepted again after 1 s of consecutive valid samples."""
import numpy as np
from plant import N_MIN, N_MAX

TS = 0.01
MAX_AGE = 0.05         # s, oldest acceptable proposal
MAX_JUMP = 1000.0      # rpm between consecutive proposals (40 L/min step, the full demand envelope)
DEV, DEV_TIME = 100.0, 0.25   # rpm; s, tolerated duration of disagreement with the measured demand
REARM = 1.0            # s of valid proposals before the AI path is used again


def validate(n_ai, age, n_meas):
    """Return the accepted feedforward and the reason code per PLC sample (0 accepted, 1 range, 2 stale, 3 jump,
    4 implausible, 5 re-arming)."""
    N = len(n_ai); out = np.empty(N); code = np.zeros(N, int); dev_t = 0.0; ok_t = REARM; last = n_ai[0]
    for k in range(N):
        x = n_ai[k]; dev_t = dev_t + TS if (np.isfinite(x) and abs(x - n_meas[k]) > DEV) else 0.0
        if not np.isfinite(x) or x < N_MIN or x > N_MAX: c = 1
        elif age[k] > MAX_AGE + 1e-9: c = 2
        elif abs(x - last) > MAX_JUMP: c = 3
        elif dev_t > DEV_TIME + 1e-9: c = 4
        else: c = 0
        if np.isfinite(x): last = x
        ok_t = 0.0 if c else ok_t + TS
        if c == 0 and ok_t < REARM: c = 5
        out[k] = x if c == 0 else n_meas[k]; code[k] = c
    return out, code
