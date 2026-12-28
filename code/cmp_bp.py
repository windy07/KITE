import numpy as np
from numba import njit
from scipy.special import expit, logsumexp

import cmp_common as cc
import ps_core as pc


@njit(cache=True)
def encode(X, tx, rx, base, per_m, per_rate, nr, nd):
    n, P = X.shape[:2]
    keys = np.full(nr*nd,-1,np.int32)
    rad = np.empty(n*P,np.int32)
    dop = np.empty(n*P,np.int32)
    ids = np.empty((n,P),np.int32)
    begin = np.zeros(n+1,np.int32)
    count = 0
    for i in range(n):
        for j in range(P):
            x,y,vx,vy = X[i,j]
            xt,yt = x-tx[0], y-tx[1]
            xr,yr = x-rx[0], y-rx[1]
            dt,dr = np.sqrt(xt*xt+yt*yt), np.sqrt(xr*xr+yr*yr)
            r = int(np.floor((dt+dr-base)*per_m+0.5)) % nr
            v = (xt*vx+yt*vy)/dt + (xr*vx+yr*vy)/dr
            d = (int(np.floor(v*per_rate+.5))+nd//2) % nd - nd//2
            index = r*nd + d+nd//2
            if keys[index] < begin[i]:
                keys[index] = count
                rad[count], dop[count] = r,d
                count += 1
            ids[i,j] = keys[index]
        begin[i+1] = count
    return rad[:count].copy(),dop[:count].copy(),ids,begin


def dirichlet(n,k):
    x = np.arange(k,dtype=float)/k
    return np.sinc(n*x)/np.sinc(x)


@njit(cache=True)
def centres(r,d,begin,z,beta,kr,kd):
    n = len(begin)-1
    norm = np.zeros(n)
    data = np.zeros(n,np.complex128)
    for i in range(n):
        for a in range(begin[i],begin[i+1]):
            data[i] += beta[a]*z[a]
            dot = 0.
            for b in range(begin[i],a):
                dot += beta[b]*kr[abs(r[a]-r[b])]*kd[abs(d[a]-d[b])]
            norm[i] += beta[a]*(beta[a]+2.*dot)
    return norm,data


@njit(cache=True)
def cross_terms(r,d,begin,beta,kr,kd,active):
    H = np.zeros((len(r),len(active)))
    for k in range(len(active)):
        i = active[k]
        for a in range(len(r)):
            dot = 0.
            for b in range(begin[i],begin[i+1]):
                dot += beta[b]*kr[abs(r[a]-r[b])]*kd[abs(d[a]-d[b])]
            H[a,k] = dot
    return H


def woodbury(grams, power, excluded):
    keep = np.flatnonzero((power>0) & (np.arange(len(power)) != excluded))
    W = np.zeros_like(grams)
    if len(keep):
        sel = np.ix_(keep,keep)
        W[sel] = np.linalg.solve(grams[sel]+np.diag(1./power[keep]),np.eye(len(keep)))
    return W


class Link:
    def __init__(self, S, l, X, grid, kr, kd):
        self.r,self.d,self.ids,self.pos = encode(X,S.T[l],S.Rx[l],S.base[l],
                                            1./S.dR,S.fc/(S.c*S.dnu),S.Kz,S.Pz)
        self.z = grid[self.r,self.d]
        self.kr,self.kd = kr,kd

    def cavity(self, weights):
        beta = np.bincount(self.ids.ravel(),weights.ravel(),minlength=len(self.r))
        norm,data = centres(self.r,self.d,self.pos,self.z,beta,self.kr,self.kd)
        return beta,norm,data

    def quadratic(self, basis, g, cutoff, power_message):
        beta,norm,data = basis
        active = np.flatnonzero(g*norm>=cutoff)
        if power_message:
            matched, unit = data.copy(),norm.copy()
        else:
            matched, unit = self.z.copy(),np.ones(len(self.r))
        if len(active):
            H = cross_terms(self.r,self.d,self.pos,beta,self.kr,self.kd,active)
            dots = np.add.reduceat(beta[:,None]*H,self.pos[:-1],axis=0)
            C = dots[active]
            C = (C+C.T)/2
            if power_message:
                H = dots
            W = woodbury(C,g[active],-1)
            v = H @ W
            matched -= v @ data[active]
            unit -= np.sum(v*H,axis=1)
            for j,i in enumerate(active):
                area = slice(i,i+1) if power_message else slice(self.pos[i],self.pos[i+1])
                v = H[area] @ woodbury(C,g[active],j)
                matched[area] = (data if power_message else self.z)[area] - v @ data[active]
                unit[area] = (norm[area] if power_message else 1.) - np.sum(v*H[area],axis=1)
            if unit.min() < -1e-9:
                raise ArithmeticError("Non-positive Woodbury precision")
            unit = np.maximum(unit,0.)
        return matched.real**2+matched.imag**2,unit


def log_ratio(g,q,s):
    return g*q/(1.+g*s)-np.log1p(g*s)


def effective(prior, llr, gbar):


    return gbar * expit(prior[:,None]+llr.sum(1,keepdims=True)-llr)


def complex_grid(S,Y):
    r = np.arange(S.Kz)*(S.Nsc-1)/S.Kz
    d = np.fft.fftfreq(S.Pz)*(S.P-1)
    return pc.rd_complex(S,Y) * np.exp(-1j*np.pi*(r[:,None]+d[None,:]))[None,:,:]/np.sqrt(S.N)


def mp_proposals(S,Y,predicted,limit,stop):
    residual = Y
    points = []
    for _ in range(limit):
        peaks,values = cc.birth_cells(S,pc.rdmaps(S,residual),1,list(predicted)+points)
        if not len(peaks) or values[0]<stop:
            break
        th = peaks[0]
        points.append(th)
        residual = residual.copy()
        for l in range(S.L):
            a = pc.atom(S,th,l)
            residual[:,:,l] -= a*np.vdot(a,residual[:,:,l])
    return np.array(points).reshape(-1,4)


class BPTBD:
    def __init__(self,S,n_birth=100,p_birth=None,p_surv=.9,t_prune=None,n_part=1000,n_pow=300,
                 sig_a=1.,c_gamma=4.,g_max=60.,iters=10,tol=1e-6,g_floor=1e-3,
                 n_max=300,lo_out=-12.,seed=0,dt=cc.DT,mp=False,mp_stop=27.):
        self.S,self.dt = S,dt
        self.rng = np.random.default_rng(seed)


        mu = 1./(30*S.xgrid.size**2*S.vgrid.size**2)
        self.lo_birth = np.log(mu) if p_birth is None else cc.logit(p_birth)
        self.lo_prune = self.lo_birth-8. if t_prune is None else cc.logit(t_prune)
        self.n_birth,self.p_surv,self.P,self.Q = n_birth,p_surv,n_part,n_pow
        self.sig_a,self.c_gamma,self.g_max = sig_a,c_gamma,g_max
        self.iters,self.tol,self.g_floor,self.n_max = iters,tol,g_floor,n_max
        self.mp,self.mp_stop,self.lo_out = mp,mp_stop,lo_out
        self.kr,self.kd = dirichlet(S.Nsc,S.Kz),dirichlet(S.P,S.Pz)
        self.X = np.empty((0,n_part,4))
        self.G = np.empty((0,S.L,n_pow))
        self.lo,self.label = np.empty(0),np.empty(0,int)
        self.n_labels = 0
        self.iterations = []
        self.dropped_energy = 0.

    def predict(self,Y):
        S,rng = self.S,self.rng
        n = len(self.lo)
        if n:
            self.X = cc.move(self.X.reshape(-1,4),self.dt,self.sig_a,rng).reshape(n,self.P,4)
            self.lo += np.log(self.p_surv)-np.logaddexp(0.,self.lo+np.log1p(-self.p_surv))

            self.G = np.maximum(rng.gamma(self.G/self.c_gamma,self.c_gamma),1e-3)
        predicted = self.X.mean(axis=1)
        grid = complex_grid(S,Y)
        if self.mp:
            cells = mp_proposals(S,Y,predicted,self.n_birth,self.mp_stop)
        else:
            cells,_ = cc.birth_cells(S,pc._wrap(grid.real**2+grid.imag**2),self.n_birth,predicted)
        self.initial_proposals = cells
        nb = len(cells)
        if nb:
            Xb = cells[:,None,:]+(rng.random((nb,self.P,4))-.5)*np.array([10.,10.,1.,1.])
            self.X = np.concatenate((self.X,Xb))
            self.G = np.concatenate((self.G,self.g_max*rng.random((nb,S.L,self.Q))))
            self.lo = np.r_[self.lo,np.full(nb,self.lo_birth)]
            self.label = np.r_[self.label,self.n_labels+1+np.arange(nb)]
            self.n_labels += nb
        return grid

    def frame(self,Y):
        S,rng = self.S,self.rng
        grid = self.predict(Y)
        n = len(self.lo)
        if not n:
            return np.empty((0,6))
        links = [Link(S,l,self.X,grid[l],self.kr,self.kd) for l in range(S.L)]
        del grid
        gbar = self.G.mean(2)
        kappa = np.zeros((S.L,n,self.P))
        llr = np.zeros((n,S.L))
        logw = np.zeros((n,self.P))
        prev_g = effective(self.lo,llr,gbar)
        lg = np.empty_like(self.G)
        for iteration in range(self.iters):
            moments = []
            incoming_x = np.empty((S.L,n,4))
            for l,link in enumerate(links):
                cavity = logw-kappa[l]
                weights = np.exp(cavity-logsumexp(cavity,axis=1,keepdims=True))
                incoming_x[l] = np.einsum("np,npk->nk",weights,self.X)
                basis = link.cavity(weights)
                moments.append(basis)
                q,s = link.quadratic(basis,prev_g[:,l],self.g_floor,True)
                lg[:,l] = log_ratio(self.G[:,l],q[:,None],s[:,None])
                llr[:,l] = logsumexp(lg[:,l],axis=1) - np.log(self.Q)
            g = effective(self.lo,llr,gbar)
            for l,link in enumerate(links):
                q,s = link.quadratic(moments[l],g[:,l],self.g_floor,False)
                coeff = np.repeat(g[:,l],np.diff(link.pos))
                kappa[l] = log_ratio(coeff,q,s)[link.ids]
                energy = g[:,l]*moments[l][1]
                self.dropped_energy = max(self.dropped_energy,float(energy[energy<self.g_floor].sum()))
            logw = kappa.sum(axis=0)
            w = np.exp(logw-logsumexp(logw,axis=1,keepdims=True))
            mean = np.einsum('np,npk->nk',w,self.X)


            delta_x = 0.
            for l in range(S.L):
                cavity = logw-kappa[l]
                weights = np.exp(cavity-logsumexp(cavity,axis=1,keepdims=True))
                updated = np.einsum("np,npk->nk",weights,self.X)
                delta_x += np.sum((updated-incoming_x[l])**2)
            change = delta_x/(S.L*n) + np.mean((g-prev_g)**2)
            prev_g = g
            if change <= self.tol:
                break
        self.iterations.append(iteration+1)
        self.lo += llr.sum(1)
        rows = np.column_stack((self.label,mean,self.lo))
        keep = np.flatnonzero(self.lo>=self.lo_prune)
        keep = keep[np.argsort(-self.lo[keep],kind="stable")[:self.n_max]]
        wgamma = np.exp(lg[keep]-logsumexp(lg[keep],axis=2,keepdims=True))
        newX = np.empty((len(keep),self.P,4))
        newG = np.empty((len(keep),S.L,self.Q))
        for j,i in enumerate(keep):
            newX[j] = self.X[i,cc.systematic(w[i],self.P,rng)]
            for l in range(S.L):
                newG[j,l] = self.G[i,l,cc.systematic(wgamma[j,l],self.Q,rng)]
        self.X,self.G = newX,newG
        self.lo,self.label = self.lo[keep],self.label[keep]
        return rows[rows[:,5]>=self.lo_out]
