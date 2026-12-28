from itertools import combinations
from math import comb

import numpy as np
from numba import njit,prange
from scipy.special import logsumexp,softmax
from scipy.optimize import linear_sum_assignment

from cmp_bp import complex_grid
from cmp_member import white_acceleration
import cmp_common as cc


@njit(cache=True)
def _weights(x):

    z = x-np.floor(x)+3.
    a = np.ones(8)
    for i in range(8):
        for j in range(8):
            if i!=j:
                a[i] *= (z-j)/(i-j)
    return a


@njit(cache=True)
def interpolate(Z,r,d,n,p):
    nr,nd = Z.shape
    a,b = _weights(r),_weights(d)
    total = 0.j
    for j in range(8):
        u = int(np.floor(r))+j-3
        for k in range(8):
            v = int(np.floor(d))+k-3
            wraps = (u//nr)*(n-1)+((v+nd//2)//nd)*(p-1)
            sign = -1 if wraps%2 else 1
            total += a[j]*b[k]*sign*Z[u%nr,v%nd]
    return total


@njit(cache=True)
def sinc_sum(x,n):
    a = round(x)
    w = np.pi*(x-a)
    z = np.sin(n*w)/(n*np.sin(w)) if abs(w)>1.e-12 else 1.
    return -z if a*(n-1)%2 else z


@njit(cache=True)
def products(grid,X,T,Rx,base,invr,invd,n,p):
    P,m = X.shape[:2]
    L,nr,nd = grid.shape
    G = np.empty((P,L,m,m))
    h = np.empty((P,L,m),np.complex128)
    r,v = np.empty(m),np.empty(m)
    for i in range(P):
        for l in range(L):
            for j in range(m):
                x,y,vx,vy = X[i,j,:4]
                a,b = x-T[l,0],y-T[l,1]
                c,d = x-Rx[l,0],y-Rx[l,1]
                dt,dr = np.hypot(a,b),np.hypot(c,d)
                r[j] = (dt+dr-base[l])*invr
                v[j] = ((a*vx+b*vy)/dt+(c*vx+d*vy)/dr)*invd
                h[i,l,j] = interpolate(grid[l],r[j],v[j],n,p)
                G[i,l,j,j] = 1.
                for k in range(j):
                    dot = sinc_sum((r[j]-r[k])/nr,n)*sinc_sum((v[j]-v[k])/nd,p)
                    G[i,l,j,k] = G[i,l,k,j] = dot
    return G,h


def sw1(G,h,V):
    if h.shape[-1]==1:
        return (V[:,:,0]*abs(h[:,:,0])**2/(1.+V[:,:,0])-np.log1p(V[:,:,0])).sum(1)
    D = G.copy()
    idx = np.arange(h.shape[-1])
    D[:,:,idx,idx] += 1./V
    sign,logdet = np.linalg.slogdet(D)
    if np.any(sign<=0):
        raise ArithmeticError("SW1 covariance is not positive definite")
    u = np.linalg.solve(D,h[...,None])[...,0]
    return ((h.conj()*u).real.sum(2)-logdet-np.log(V).sum(2)).sum(1)


@njit(cache=True,parallel=True)
def _volume(F,positions,vg,T,Rx,base,invr,invd,threshold,which):
    out = np.zeros(len(positions),np.int64)
    for i in prange(len(positions)):
        x,y = positions[i]
        R = np.empty(len(T),np.int64)
        vx = np.empty((len(T),len(vg)))
        vy = np.empty_like(vx)
        for l in range(len(T)):
            a,b = x-T[l,0],y-T[l,1]
            c,d = x-Rx[l,0],y-Rx[l,1]
            dt,dr = np.hypot(a,b),np.hypot(c,d)
            R[l] = int(np.floor((dt+dr-base[l])*invr+.5))%F.shape[1]
            for t in range(len(vg)):
                vx[l,t] = vg[t]*(a/dt+c/dr)*invd
                vy[l,t] = vg[t]*(b/dt+d/dr)*invd
        count = 0
        for j in range(len(vg)):
            for k in range(len(vg)):
                total = 0.
                for l in range(len(T)):
                    u = int(np.floor(vx[l,j]+vy[l,k]+.5))%F.shape[2]
                    total += F[l,R[l],u]
                if total > threshold:
                    if which[i] == count:
                        out[i] = j*len(vg)+k
                    count += 1
        if which[i]<0:
            out[i] = count
    return out


def birth_indices(S,F,volume,threshold,N,rng,taken,n_peaks,rho):
    grid = S.xgrid
    v = S.vgrid
    shape = (len(grid),len(grid),len(v),len(v))
    size = np.prod(shape)
    if volume:
        mesh = np.stack(np.meshgrid(grid,grid,indexing="ij"),axis=-1).reshape(-1,2)
        args = (v,S.T,S.Rx,S.base,1./S.dR,S.fc/(S.c*S.dnu),threshold)
        counts = _volume(F,mesh,*args,np.full(len(mesh),-1,np.int64))
        cum = counts.cumsum()
        if cum[-1]==0:
            raise ValueError("No EPF birth cells at the specified volume threshold")
        draw = rng.integers(cum[-1],size=N)
        pos = np.searchsorted(cum,draw,side="right")
        vel = _volume(F,mesh[pos],*args,draw-cum[pos]+counts[pos])
        return pos*len(v)**2+vel,np.full(N,np.log(cum[-1]/size))
    import ps_core as pc
    X,u = cc.birth_cells(S,pc._wrap(F),n_peaks,taken)
    ids = rng.integers(size,size=N)
    if not len(X):
        return ids,np.zeros(N)
    lo = np.array([grid[0],grid[0],v[0],v[0]])
    step = np.array([grid[1]-grid[0]]*2+[v[1]-v[0]]*2)
    flat = np.ravel_multi_index(np.rint((X-lo)/step).astype(int).T,shape)
    weights = .75*softmax(u/3.)+.25/len(u)
    local = rng.random(N)<rho
    ids[local] = rng.choice(flat,size=local.sum(),p=weights)
    order = np.argsort(flat)
    ix = order[np.minimum(len(flat)-1,np.searchsorted(flat[order],ids))]
    density_ratio = 1.-rho+rho*size*weights[ix]*(flat[ix]==ids)
    return ids,-np.log(density_ratio)


def sample_births(S,F,N,rng,volume,threshold,taken,n_peaks,rho):
    ids,ratios = birth_indices(S,F,volume,threshold,N,rng,taken,n_peaks,rho)
    g,v = S.xgrid,S.vgrid
    i,j,k,l = np.unravel_index(ids,(len(g),len(g),len(v),len(v)))
    centre = np.column_stack((g[i],g[j],v[k],v[l]))
    width = .5*np.array([g[1]-g[0]]*2+[v[1]-v[0]]*2)
    limit = np.array([g[-1],g[-1],v[-1],v[-1]])
    X = rng.uniform(np.maximum(centre-width,-limit),np.minimum(centre+width,limit))
    scale = np.exp(rng.uniform(np.log(.25),np.log(40.),size=(N,1)))
    power = scale*rng.uniform(.5,1.5,(N,S.L))
    return np.column_stack((X,power)),ratios


def predicted(X,dt):
    pred = X.mean(axis=0)
    pred[:,:2] += dt*pred[:,2:4]
    return pred


def label_sets(m):
    return [sel for k in range(m+1) for sel in combinations(range(m),k)]


def transition_terms(m,n,sets,pred_ll):


    log_prior = np.full(len(sets),-np.inf)
    log_q = np.full(len(sets),-np.inf)
    for j,sub in enumerate(sets):
        c = len(sub)
        if c<=n:
            log_prior[j] = -np.log(min(m,n)+1)-np.log(comb(m,c))
            log_q[j] = pred_ll[j]
    log_q -= logsumexp(log_q)
    return log_prior,log_q


class ExtendedPF:
    def __init__(self,S,seed=0,particles=500,volume=False,birth_threshold=3.,
                 n_peaks=100,rho=.95,q=1.,sigma_power=.01,dt=cc.DT,
                 max_count=6,relative_aux=True):
        self.S,self.dt,self.q = S,dt,q
        self.N,self.max_count = particles,max_count
        self.volume,self.threshold = volume,birth_threshold
        self.n_peaks,self.rho = n_peaks,rho
        self.sigma_power,self.relative_aux = sigma_power,relative_aux
        self.rng = np.random.default_rng(seed)
        self.X = np.empty((self.N,0,4+S.L))
        self.labels = np.empty(0,int)
        self.n_labels = self.at_cap = self.diffuse = 0
        self.count_prob = []
        self.ess = []

    def stats(self,states):
        S = self.S
        return products(self.grid,states,S.T,S.Rx,S.base,1./S.dR,
                        S.fc/(S.c*S.dnu),S.Nsc,S.P)

    def likelihood(self,states):
        if states.shape[1]==0:
            return np.zeros(len(states))
        G,h = self.stats(states)
        return sw1(G,h,states[:,:,4:].transpose(0,2,1))

    def survivors(self,n,sub,mean):
        draws = np.empty((n,len(sub),self.X.shape[-1]))
        aux = np.broadcast_to(mean[list(sub)],draws.shape).copy()
        correction = np.zeros(n)
        for j,index in enumerate(sub):
            start = self.X[self.rng.integers(self.N,size=n),index]
            aux[:,j,:4] = white_acceleration(start[:,:4],self.dt,self.q,self.rng)
            v = start[:,4:]+self.sigma_power*self.rng.standard_normal(start[:,4:].shape)
            aux[:,j,4:] = np.maximum(v,.001)
            ll = self.likelihood(aux)
            selected = self.rng.choice(n,size=n,p=softmax(ll))
            draws[:,j] = aux[selected,j]
            correction += logsumexp(ll)-ll[selected]
            if self.relative_aux:
                correction -= np.log(n)
            aux[:,j] = mean[index]
        return draws,correction

    def propagate(self,mean):
        m = len(self.labels)
        allowed = range(max(0,m-1), min(m+1,self.max_count)+1)
        top = max(allowed)
        sets = label_sets(m)
        pred_ll = [self.likelihood(mean[None,list(sub)])[0] for sub in sets]
        trans = {n:transition_terms(m,n,sets,pred_ll) for n in allowed if n}
        chosen = self.rng.choice(len(sets),size=self.N,p=np.exp(trans[top][1]))
        sizes = np.bincount(chosen,minlength=len(sets))
        nb = sum(n*(top-len(sub)) for sub,n in zip(sets,sizes) if n)
        F = self.grid.real**2+self.grid.imag**2
        births,log_ratio = sample_births(self.S,F,nb,self.rng,self.volume,self.threshold,
                                         mean[:,:4],self.n_peaks,self.rho)
        offset = 0
        groups = {n:[] for n in allowed}
        for j,sub in enumerate(sets):
            size,c = int(sizes[j]),len(sub)
            if not size:
                continue
            X,corr = self.survivors(size,sub,mean)
            end = offset+size*(top-c)
            extra = births[offset:end].reshape(size,top-c,self.X.shape[-1])
            log_birth = log_ratio[offset:end].reshape(size,top-c)
            offset = end
            X = np.concatenate((X,extra),axis=1)

            G,h = self.stats(X)
            for n in allowed:
                if n==0 or c>n:
                    continue
                prior,q = trans[n]
                ll = sw1(G[:,:,:n,:n],h[:,:,:n],X[:,:n,4:].transpose(0,2,1))
                logw = ll+prior[j]-q[j]+corr+log_birth[:,:n-c].sum(1)
                groups[n].append((sub,X[:,:n],logw))
        posterior = np.full(top+1,-np.inf)
        for n in allowed:
            if n==0:
                posterior[0] = 0.
            elif groups[n]:
                logw = np.concatenate([z[2] for z in groups[n]])
                posterior[n] = logsumexp(logw)-np.log(len(logw))

        posterior -= logsumexp(posterior)
        return posterior,groups

    def frame(self,Y):
        self.grid = complex_grid(self.S,Y)
        mean = predicted(self.X,self.dt)
        logp,groups = self.propagate(mean)
        prob = np.exp(logp)
        self.count_prob.append(prob)


        winner = int(np.argmax(prob))
        self.diffuse += int(prob[winner]<.5)
        self.at_cap += int(winner==self.max_count)
        n = int(np.argmax(logp[1:]))+1
        entries = groups[n]
        logmass = np.array([logsumexp(z[2]) for z in entries])
        sub,base,w0 = entries[np.argmax(logmass)]
        anchor = np.einsum("p,pij->ij",softmax(w0),base[:,:,:4])
        aligned = []
        for source,samples,lw in entries:
            if source == sub:
                aligned.append(samples)
                continue


            perm = np.full(n,-1,int)
            for i,j in enumerate(sub):
                if j in source:
                    perm[i] = source.index(j)
            remaining = np.setdiff1d(np.arange(n),perm)
            free = np.flatnonzero(perm<0)
            if len(free):
                x = np.einsum("p,pij->ij",softmax(lw),samples[:,:,:4])
                delta = (anchor[free,None]-x[None,remaining])/[10.,10.,1.,1.]
                i,j = linear_sum_assignment((delta**2).sum(2))
                perm[free[i]] = remaining[j]
            aligned.append(samples[:,perm])
        X = np.concatenate(aligned,axis=0)
        w = softmax(np.concatenate([u[2] for u in entries]))
        self.ess.append(1./(w@w))
        est = np.einsum("p,pij->ij",w,X[:,:,:4])
        new = n-len(sub)
        labels = np.r_[self.labels[list(sub)],self.n_labels+1+np.arange(new)]
        self.n_labels += new

        if winner:
            self.labels = labels
            self.X = X[cc.systematic(w,self.N,self.rng)]
        else:
            self.labels = np.empty(0,int)
            self.X = np.empty((self.N,0,4+self.S.L))


        alternative = np.delete(logp,n).max()
        score = logp[n]-alternative if np.isfinite(alternative) else -np.log(np.finfo(float).tiny)
        return np.column_stack((labels,est,np.full(n,score)))
