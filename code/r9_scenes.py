import numpy as np

DT = 0.5

def truth_path(S, rng, nfr, turn_deg):
    x0 = S.area * (2 * rng.random(2) - 1) * 0.6
    ang = 2 * np.pi * rng.random()
    sp = 8 + 8 * rng.random()
    v0 = sp * np.array([np.cos(ang), np.sin(ang)])
    w = np.deg2rad(turn_deg)
    tau = (np.arange(nfr) - (nfr - 1) / 2) * DT
    out = np.empty((nfr, 4))
    for k, t in enumerate(tau):
        if w == 0:
            out[k] = np.r_[x0 + v0 * t, v0]
        else:
            Rt = np.array([[np.cos(w * t), -np.sin(w * t)], [np.sin(w * t), np.cos(w * t)]])
            G = np.array([[np.sin(w * t), -(1 - np.cos(w * t))], [(1 - np.cos(w * t)), np.sin(w * t)]]) / w
            out[k] = np.r_[x0 + G @ v0, Rt @ v0]
    return out

MANOEUVRES = {"turn1.5": ((0, 1.5, 0.0),), "turn5": ((0, 5.0, 0.0),), "s-turn": ((0, 3.0, 0.0), (15, -3.0, 0.0)),
              "late-turn": ((0, 0.0, 0.0), (12, 4.0, 0.0)), "accel": ((0, 0.0, 0.3),), "brake-turn": ((0, 2.0, -0.2),)}
