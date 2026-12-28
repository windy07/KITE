import math

import numpy as np
from numba import njit, prange
from chip13 import emit

SC = np.array([5.0, 5.0, 0.5, 0.5, math.pi / 180])
GS = 64.0
NEAR, FLOOR = 10.0, 0.25
SYNC, RESET = 10.0, 0.005


def bessel_table(smax=160.0):
    from scipy.special import i0e
    s = np.arange(int(smax * GS) + 2) / GS
    return i0e(2 * s) * np.exp(2 * s)


def overlap_table():
    x = np.arange(int(NEAR * 64) + 2) / 64
    out = []
    for n in (256, 64):
        k = np.arange(n) - (n - 1) / 2
        ph = np.exp(2j * np.pi * np.outer(x, k) / (4 * n))
        out += [np.abs(ph.mean(1)) ** 2, np.abs((ph * (k / np.sqrt(np.mean(k ** 2)))).mean(1)) ** 2]
    return np.array(out)


BT = bessel_table()


BT_CERT = bessel_table(322.) * math.exp(-.5/(GS*GS)-1.e-12)
RT = overlap_table()
SQ = np.sqrt(np.arange(65536) / 256.0).astype(np.float64)


class Net:

    def __init__(self, path, exact_geometry=False):
        z = np.load(path, allow_pickle=False)
        g = lambda k: np.ascontiguousarray(np.asarray(z[k], float))
        self.par = (g("W1"), g("b1"), g("W2"), g("b2"), g("We"), g("be"), g("Wm"), g("bm"), g("Wa"), g("ba"), exact_geometry)
        self.sd0, self.e0 = np.exp(g("ls0")), np.exp(g("le0"))

    def fresh(self, a0, kind, anc, offset=None):
        n = len(a0)
        s = self.sd0[kind]
        nx = 5 if offset is None else 5 + len(offset[0])
        P, u = np.zeros((n, nx, nx)), np.zeros((n, nx))
        for i, v in enumerate((s[0], s[0], s[1], s[1], s[2])):
            P[:, i, i] = v * v
        if offset is not None:
            u[:, 5:], P[:, 5:, 5:] = offset[0], offset[1]
        return dict(a0=np.array(a0, float).reshape(n, 5), anc=np.broadcast_to(np.asarray(anc, float), (n,)).copy(), u=u, P=P,
                    Se=np.zeros(n), n=np.zeros(n), lz=np.zeros(n), kind=np.full(n, kind, np.int64), e0=np.full(n, self.e0[kind]))


@njit(cache=True, fastmath=True)
def _path(x, y, vx, vy, w, tau, st, D):
    t = w * tau
    if abs(t) < 1e-3:
        A, B = tau * (1 - t * t / 6), tau * t / 2
        dA, dB = -t * tau * tau / 3, tau * tau / 2 * (1 - t * t / 4)
        s, c = math.sin(t), math.cos(t)
    else:
        s, c = math.sin(t), math.cos(t)
        A, B = s / w, (1 - c) / w
        dA, dB = (tau * c - A) / w, (tau * s - B) / w
    st[0], st[1] = x + A * vx - B * vy, y + B * vx + A * vy
    st[2], st[3] = c * vx - s * vy, s * vx + c * vy
    D[0, 0], D[0, 1], D[0, 2], D[0, 3], D[0, 4] = 1.0, 0.0, A, -B, dA * vx - dB * vy
    D[1, 0], D[1, 1], D[1, 2], D[1, 3], D[1, 4] = 0.0, 1.0, B, A, dB * vx + dA * vy
    D[2, 0], D[2, 1], D[2, 2], D[2, 3], D[2, 4] = 0.0, 0.0, c, -s, -tau * st[3]
    D[3, 0], D[3, 1], D[3, 2], D[3, 3], D[3, 4] = 0.0, 0.0, s, c, tau * st[2]


@njit(cache=True, fastmath=True)
def _overlap(i, j, nb, nc):
    ov = 0.0
    for c in range(nc):
        dy, dx = abs(i - nb[c, 0]), abs(j - nb[c, 1])
        if dy < NEAR and dx < NEAR:
            a, b = int(dy * 64 + 0.5), int(dx * 64 + 0.5)
            ov = max(ov, RT[0, a] * (RT[2, b] + RT[3, b]) + RT[1, a] * RT[2, b])
    return ov


@njit(cache=True)
def whiten(M_, nodes, n):
    R = int(NEAR)
    nb = np.empty((n, 2))
    for c in range(n):
        i0, j0 = int(math.floor(nodes[c, 0] + 0.5)), int(math.floor(nodes[c, 1] + 0.5))
        for q in range(n):
            d = nodes[q, 1] - nodes[c, 1]
            nb[q, 0], nb[q, 1] = nodes[q, 0], nodes[c, 1] + d - 256.0 * math.floor(d / 256.0 + 0.5)
        for i in range(i0 - R, i0 + R + 1):
            for j in range(j0 - R, j0 + R + 1):
                done = False
                for q in range(c):
                    if abs(i - math.floor(nb[q, 0] + 0.5)) <= R and abs(j - math.floor(nb[q, 1] + 0.5)) <= R:
                        done = True
                if done:
                    continue
                v = M_[i & 1023, j & 255] / max(1.0 - _overlap(i, j, nb, n), FLOOR)
                M_[i & 1023, j & 255] = np.uint16(min(v, 65535.0))


@njit(cache=True)
def _work(L, H, M, nx):
    return (np.empty(4), np.empty((4, 5)), np.empty(L), np.empty(L), np.empty((L, 2, 5)), np.empty(6), np.empty(H), np.empty(H),
            np.empty(M), np.empty(M), np.empty(9), np.empty((2, nx)), np.empty((nx, 2)), np.empty(nx), np.empty((16, 2)))


@njit(cache=True, fastmath=True)
def _attend(M_, r, d, a, b, c, rows, iw, se, w, wt, BT, top, nb, nc):
    nm = se.size
    fr = 2 if a > 2.25 else 1
    fq = 2 if c > 6.76 else 1
    a += 0.12 * fr * fr
    c += 0.12 * fq * fq
    det = a * c - b * b
    if a <= 0.0 or c <= 0.0 or det <= 1e-9 * a * c:
        return -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, a, c
    g0, g1, g2 = c / det, -b / det, a / det
    ci, cj = int(math.floor(r + 0.5)), int(math.floor(d + 0.5))
    dx0 = cj - d
    C2 = iw * g2 * fq * fq
    rho = math.exp(-2.0 * C2)
    sw, sy, sx, syy, syx, sxx = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    tw, ty, tx, tyy, tyx, txx, ga, rb = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for i in range(rows):
        dy = ci - r + fr * (i - rows // 2)
        E0 = iw * (g0 * dy * dy + 2 * g1 * dy * dx0 + g2 * dx0 * dx0)
        if E0 > 600.0:
            continue
        B2 = 2.0 * iw * fq * (g1 * dy + g2 * dx0)
        wt[4] = math.exp(-E0)
        up, dn = math.exp(-B2 - C2), math.exp(B2 - C2)
        for j in range(4):
            wt[5 + j] = wt[4 + j] * up
            wt[3 - j] = wt[4 - j] * dn
            up *= rho
            dn *= rho
        row_ = M_[(ci + (i - rows // 2) * fr) & 1023]
        for j in range(9):
            v = wt[j]
            if v < 1e-7:
                continue
            dx = dx0 + fq * (j - 4)
            sw += v
            sy += v * dy
            sx += v * dx
            syy += v * dy * dy
            syx += v * dy * dx
            sxx += v * dx * dx
            pq = row_[(cj + (j - 4) * fq) & 255]
            s1 = SQ[pq]
            s0 = 0.0
            if nc == 0:
                for m in range(nm):
                    s2 = s1 * se[m]
                    kk = int(s2)
                    if kk > top:
                        kk = top
                    s2 -= kk
                    s0 += w[m] * (BT[kk] + s2 * (BT[kk + 1] - BT[kk]))
                s0 *= v
            else:
                ov = _overlap(ci + (i - rows // 2) * fr, cj + (j - 4) * fq, nb, nc)
                s1 *= math.sqrt(max(1.0 - ov, 0.0))
                for m in range(nm):
                    s2 = s1 * se[m]
                    kk = int(s2)
                    if kk > top:
                        kk = top
                    s2 -= kk
                    s0 += w[m] * math.exp(se[m] * se[m] / (GS * GS) * ov) * (BT[kk] + s2 * (BT[kk + 1] - BT[kk]))
                s0 *= v
                rb += s0 * ov
            tw += s0
            ty += s0 * dy
            tx += s0 * dx
            tyy += s0 * dy * dy
            tyx += s0 * dy * dx
            txx += s0 * dx * dx
            ga += s0 * (pq * 0.00390625 - 1.0)
    if sw <= 0.0:
        return -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, g0, g1, g2, a, c
    s0 = 1.0 / sw
    rb = 1.0 - rb / tw
    m0r, m0q, tot, tr, tq, ga = sy * s0, sx * s0, tw * s0, ty * s0, tx * s0, ga * s0
    prr, prq, pqq = syy * s0 - m0r * m0r, syx * s0 - m0r * m0q, sxx * s0 - m0q * m0q
    crr = tyy * s0 - 2 * m0r * tr + m0r * m0r * tot
    crq = tyx * s0 - m0r * tq - m0q * tr + m0r * m0q * tot
    cqq = txx * s0 - 2 * m0q * tq + m0q * m0q * tot
    return tot, tr - m0r * tot, tq - m0q * tot, crr, crq, cqq, prr, prq, pqq, ga, rb, g0, g1, g2, a, c


@njit(cache=True, fastmath=True)
def _update(tot, tr, tq, crr, crq, cqq, prr, prq, pqq, a, b, c, eps):
    Z = (1 - eps) * tot + eps
    f1, f0 = (1 - eps) / Z, eps / Z
    mx, my = f1 * tr, f1 * tq
    d1 = prr - (f1 * crr + f0 * prr - mx * mx)
    d2 = prq - (f1 * crq + f0 * prq - mx * my)
    d3 = pqq - (f1 * cqq + f0 * pqq - my * my)


    det = a*c-b*b
    tratio = (c*d1-2*b*d2+a*d3)/det
    dratio = (d1*d3-d2*d2)/det
    sh = max(1., (tratio+math.sqrt(max(tratio*tratio-4*dratio,0.)))/1.9)
    return Z, f1, mx, my, d1 / sh, d2 / sh, d3 / sh


@njit(cache=True, fastmath=True)
def _reset(M_, l, r, d, c, nx, J, uo, Po, uq, Pq, v0, rows, iw, se, w, wt, BT, top, nb, nc, eps, Zc):
    o = 5 + l
    R0, R1 = np.zeros(nx), np.zeros(nx)
    a, b = v0, 0.0
    for i in range(nx):
        if i != o:
            for j in range(5):
                R0[i] += J[l, 0, j] * Po[j, i]
                R1[i] += J[l, 1, j] * Po[j, i]
    R0[o] = v0
    for j in range(5):
        a += R0[j] * J[l, 0, j]
        b += R0[j] * J[l, 1, j]
    tot, tr, tq, crr, crq, cqq, prr, prq, pqq, ga, rb, g0, g1, g2, a, c = _attend(M_, r - uo[o], d, a, b, c, rows, iw, se, w, wt, BT, top, nb, nc)
    if tot < 0.0:
        return (1 - RESET) * Zc
    Zr, f1, mx, my, d1, d2, d3 = _update(tot, tr, tq, crr, crq, cqq, prr, prq, pqq, a, b, c, eps)
    Z = (1 - RESET) * Zc + RESET * Zr
    q = RESET * Zr / Z
    if q > 0.01:
        U2, P2 = uo.copy(), Po.copy()
        U2[o] = 0.0
        P2[o, :] = 0.0
        P2[:, o] = 0.0
        P2[o, o] = v0
        k0, k1 = R0 * g0 + R1 * g1, R0 * g1 + R1 * g2
        for i in range(nx):
            U2[i] += k0[i] * mx + k1[i] * my
            for j in range(nx):
                P2[i, j] -= (k0[i] * d1 + k1[i] * d2) * k0[j] + (k0[i] * d2 + k1[i] * d3) * k1[j]
        dU = U2 - uq
        for i in range(nx):
            for j in range(nx):
                Pq[i, j] = (1 - q) * Pq[i, j] + q * P2[i, j] + q * (1 - q) * dU[i] * dU[j]
        for i in range(nx):
            uq[i] += q * dU[i]
    return Z


@njit(cache=True)
def velocity_gradient(ax, ay, bx, by, dt, dr, vx, vy):
    ra = (ax*vx+ay*vy)/(dt*dt)
    rb = (bx*vx+by*vy)/(dr*dr)
    return (vx-ax*ra)/dt+(vx-bx*rb)/dr, (vy-ay*ra)/dt+(vy-by*rb)/dr


@njit(cache=True, fastmath=True)
def _frame(Q, row, tau, q, a0, u, P, Se, nr, lz, kind, e0, area, par, BT, sc, T, Rx, base, fc_c, dR, dnu, nul, nn, W, simulation=None):
    W1, b1, W2, b2, We, be, Wm, bm, Wa, ba, exact_geometry = par
    st, D, r0, d0, J, z, h1, h2, se, w, wt, JP, K, u0, nb = W
    L, H, M, nx = Q.shape[1], b1.size, bm.size, u.shape[1]
    top = BT.size - 2
    rows = 5 if nx == 5 else 9
    uq, Pq = u[q], P[q]
    _path(a0[q, 0] + sc[0] * uq[0], a0[q, 1] + sc[1] * uq[1], a0[q, 2] + sc[2] * uq[2], a0[q, 3] + sc[3] * uq[3], a0[q, 4] + sc[4] * uq[4], tau, st, D)
    if abs(st[0]) > area or abs(st[1]) > area:
        return 0.0
    sr_, sq_ = 0.0, 0.0
    for l in range(L):
        ax, ay = st[0] - T[l, 0], st[1] - T[l, 1]
        bx, by = st[0] - Rx[l, 0], st[1] - Rx[l, 1]
        dt, dr = math.sqrt(ax * ax + ay * ay), math.sqrt(bx * bx + by * by)
        gx, gy = ax / dt + bx / dr, ay / dt + by / dr
        r0[l] = (dt + dr - base[l]) / dR
        d0[l] = fc_c * (gx * st[2] + gy * st[3]) / dnu
        if exact_geometry:
            hx, hy = velocity_gradient(ax, ay, bx, by, dt, dr, st[2], st[3])
        for i in range(5):
            J[l, 0, i] = (gx * D[0, i] + gy * D[1, i]) / dR * sc[i]
            J[l, 1, i] = fc_c * (gx * D[2, i] + gy * D[3, i]) / dnu * sc[i]
            if exact_geometry:
                J[l, 1, i] += fc_c * (hx*D[0,i] + hy*D[1,i]) / dnu * sc[i]
        for i in range(5):
            s1, s2 = 0.0, 0.0
            for j in range(5):
                s1 += Pq[i, j] * J[l, 0, j]
                s2 += Pq[i, j] * J[l, 1, j]
            sr_ += J[l, 0, i] * s1
            sq_ += J[l, 1, i] * s2
        if nx > 5:
            r0[l] += uq[5 + l]
            s1 = 0.0
            for i in range(5):
                s1 += J[l, 0, i] * Pq[i, 5 + l]
            sr_ += 2 * s1 + Pq[5 + l, 5 + l]
    for i in range(nx):
        u0[i] = uq[i]
    eh = max((Se[q] + 4.0 * e0[q]) / (nr[q] + 4.0), 0.25)
    z[0], z[1], z[2] = math.log(eh), 0.5 * math.log1p(nr[q]) - 1.0, min(max(lz[q] / 10.0, -1.0), 4.0)
    z[3], z[4], z[5] = 0.5 * math.log(max(sr_, 0.0) / L + 0.05), 0.5 * math.log(max(sq_, 0.0) / L + 0.05), float(kind[q])
    for i in range(H):
        s1 = b1[i]
        for j in range(6):
            s1 += z[j] * W1[j, i]
        h1[i] = math.tanh(s1)
    for i in range(H):
        s1 = b2[i]
        for j in range(H):
            s1 += h1[j] * W2[j, i]
        h2[i] = h1[i] + math.tanh(s1)
    s2 = 0.0
    for m in range(M):
        s0, s1 = be[m] + z[0], bm[m]
        for j in range(H):
            s0 += h2[j] * We[j, m]
            s1 += h2[j] * Wm[j, m]
        se[m] = math.exp(min(max(s0, -3.0), 6.0))
        w[m] = s1
    shift = max(w)
    for m in range(M):
        w[m] = math.exp(w[m]-shift)
        s2 += w[m]
    for m in range(M):
        w[m] = w[m] / s2 * math.exp(-se[m])
        se[m] = math.sqrt(se[m]) * GS
    s0, s1 = ba[0], ba[1]
    for j in range(H):
        s0 += h2[j] * Wa[j, 0]
        s1 += h2[j] * Wa[j, 1]
    eps, iw = 1 / (1 + math.exp(-s0)), 0.5 * math.exp(-min(max(s1, -1.5), 1.5))
    lf = 0.0
    for l in range(L):
        r, d = r0[l], d0[l]
        for i in range(5):
            r += J[l, 0, i] * (uq[i] - u0[i])
            d += J[l, 1, i] * (uq[i] - u0[i])
        if nx > 5:
            r += uq[5 + l] - u0[5 + l]
        nc = 0
        for k in range(nn[row]):
            dx = nul[row, l, k, 1] - d
            dx -= 256.0 * math.floor(dx / 256.0 + 0.5)
            if abs(r - nul[row, l, k, 0]) < 2 * NEAR and abs(dx) < 2 * NEAR and nc < 16:
                nb[nc, 0], nb[nc, 1] = nul[row, l, k, 0], d + dx
                nc += 1
        a, b, c = 0.0, 0.0, 0.0
        for i in range(nx):
            s1, s2 = 0.0, 0.0
            for j in range(5):
                s1 += J[l, 0, j] * Pq[j, i]
                s2 += J[l, 1, j] * Pq[j, i]
            if nx > 5:
                s1 += Pq[5 + l, i]
            JP[0, i], JP[1, i] = s1, s2
            if i < 5:
                a += s1 * J[l, 0, i]
                b += s1 * J[l, 1, i]
                c += s2 * J[l, 1, i]
        if nx > 5:
            a += JP[0, 5 + l]
        if simulation is not None:
            emit(Q[row, l], r, d, a, b, c, z, l, T[l], Rx[l], base[l], simulation)
        tot, tr, tq, crr, crq, cqq, prr, prq, pqq, ga, rb, g0, g1, g2, a1, c1 = _attend(Q[row, l], r, d, a, b, c, rows, iw, se, w, wt, BT, top, nb, nc)
        if tot < 0.0:
            continue
        Z, f1, mx, my, d1, d2, d3 = _update(tot, tr, tq, crr, crq, cqq, prr, prq, pqq, a1, b, c1, eps)
        uo, Po = uq, Pq
        if nx > 5 and Z < 1.0:
            uo, Po = uq.copy(), Pq.copy()
        for i in range(nx):
            K[i, 0] = JP[0, i] * g0 + JP[1, i] * g1
            K[i, 1] = JP[0, i] * g1 + JP[1, i] * g2
            uq[i] += K[i, 0] * mx + K[i, 1] * my
        for i in range(nx):
            s1 = K[i, 0] * d1 + K[i, 1] * d2
            s2 = K[i, 0] * d2 + K[i, 1] * d3
            for j in range(i + 1):
                Pq[i, j] -= s1 * K[j, 0] + s2 * K[j, 1]
                Pq[j, i] = Pq[i, j]
        if nx > 5:
            if Z < 1.0:
                Z = _reset(Q[row, l], l, r, d, c, nx, J, uo, Po, uq, Pq, (SYNC / dR) ** 2, rows, iw, se, w, wt, BT, top, nb, nc, eps, Z)
            else:
                Z *= 1 - RESET
        Se[q] += f1 * ga
        nr[q] += rb
        if simulation is not None:
            simulation[3][l,97] = math.log(Z)
        lf += math.log(Z)
    lz[q] += lf
    return lf


@njit(cache=True, parallel=True)
def advance(Q, rows, times, a0, anc, u, P, Se, nr, lz, kind, e0, on, area, par, BT, sc, T, Rx, base, fc_c, dR, dnu, nul, nn, last):
    for q in prange(a0.shape[0]):
        if not on[q]:
            continue
        W = _work(Q.shape[1], par[1].size, par[7].size, u.shape[1])
        for f in range(rows.size):
            last[q, f] = _frame(Q, rows[f], times[f] - anc[q], q, a0, u, P, Se, nr, lz, kind, e0, area, par, BT, sc, T, Rx, base, fc_c, dR, dnu, nul, nn, W)


@njit(cache=True, parallel=True)
def extend(Q, lo, kmin, dt, drop, a0, anc, u, P, Se, nr, lz, kind, e0, on, area, par, BT, sc, T, Rx, base, fc_c, dR, dnu, nul, nn):
    ring = Q.shape[0]
    for q in prange(a0.shape[0]):
        if not on[q]:
            continue
        W = _work(Q.shape[1], par[1].size, par[7].size, u.shape[1])
        bu, bP, bS, bn, bz, bk = u[q].copy(), P[q].copy(), Se[q], nr[q], lz[q], lo[q]
        for k in range(lo[q] - 1, kmin - 1, -1):
            _frame(Q, k % ring, k * dt - anc[q], q, a0, u, P, Se, nr, lz, kind, e0, area, par, BT, sc, T, Rx, base, fc_c, dR, dnu, nul, nn, W)
            if lz[q] > bz:
                bu[:], bP[:], bS, bn, bz, bk = u[q], P[q], Se[q], nr[q], lz[q], k
            elif lz[q] < bz - drop:
                break
        u[q], P[q], Se[q], nr[q], lz[q], lo[q] = bu, bP, bS, bn, bz, bk


@njit(cache=True, parallel=True)
def causal(Q, k0, k1, dt, a0, anc, u, P, Se, nr, lz, kind, e0, area, par, BT, sc, T, Rx, base, fc_c, dR, dnu, nul, nn):
    ring = Q.shape[0]
    for q in prange(a0.shape[0]):
        W = _work(Q.shape[1], par[1].size, par[7].size, u.shape[1])
        for k in range(k0[q], k1 + 1):
            _frame(Q, k % ring, k * dt - anc[q], q, a0, u, P, Se, nr, lz, kind, e0, area, par, BT, sc, T, Rx, base, fc_c, dR, dnu, nul, nn, W)


def window_order(F):
    c = (F - 1) / 2
    return np.array(sorted(range(F), key=lambda k: (abs(k - c), -k)), np.int64)


NONE = (np.zeros((1, 8, 1, 2), np.float32), np.zeros(4096, np.int64))


def _args(tk):
    return tk["a0"], tk["anc"], tk["u"], tk["P"], tk["Se"], tk["n"], tk["lz"], tk["kind"], tk["e0"]


def read(net, geo, Q, rows, times, tk, on=None, nul=NONE, area=1000.0):
    n = len(tk["a0"])
    rows, times = np.asarray(rows, np.int64), np.asarray(times, float)
    on = np.ones(n, np.uint8) if on is None else np.asarray(on).astype(np.uint8)
    last = np.zeros((n, len(rows)))
    advance(Q, rows, times, *_args(tk), on, area, net.par, BT, SC, *geo, *nul, last)
    return last


def arcs(tk):
    return tk["a0"] + tk["u"][:, :5] * SC


def take(tk, idx):
    return {k: v[idx] for k, v in tk.items()}


def join(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
