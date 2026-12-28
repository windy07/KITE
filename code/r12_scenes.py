import numpy as np

import r9_scenes as s9

DT = s9.DT

DENSE8_SNR = (-30, -34, -36, -38, -38, -40, -40, -42)

def crossing_truth_at(S, rng, nfr, kc, dt=DT):
    x0 = S.area * (2 * rng.random(2) - 1) * 0.6
    ang = 2 * np.pi * rng.random()
    sp = 8 + 8 * rng.random(2)
    d = np.deg2rad(15 + 45 * rng.random()) * np.sign(rng.standard_normal())
    v = np.array([[sp[0] * np.cos(ang), sp[0] * np.sin(ang)], [sp[1] * np.cos(ang + d), sp[1] * np.sin(ang + d)]])
    tau = (np.arange(nfr) - (kc - 0.5)) * dt
    return [np.column_stack([x0 + v * t, v]) for t in tau]
