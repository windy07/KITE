import numpy as np
from numba import njit
from scipy.stats import gamma

from cmp_dpa import Labeler
import ps_core as pc


@njit(cache=True)
def softened(x,y,allowance):
    return np.hypot(max(0.,abs(x)-allowance),max(0.,abs(y)-allowance))


@njit(cache=True)
def form(plots,start,dt,holes,vmax,amax,sigma,beta,velocity_error):
    n = len(start)-1
    path = np.full((len(plots),n),-1,np.int64)
    score = plots[:,4].copy()
    last = np.full(len(plots),-1,np.int64)
    for t in range(n):
        for k in range(start[t],start[t+1]):
            path[k,t] = k
            best = 0.
            predecessor = -1
            scan = -1
            for p in range(max(0,t-holes-1),t):
                gap = (t-p)*dt
                tol = beta*np.sqrt(2.)*sigma/gap
                radius = (vmax+tol)*gap
                for j in range(start[p],start[p+1]):
                    if score[j]<=best:
                        continue
                    dx = plots[k,0]-plots[j,0]
                    if abs(dx)>radius:
                        continue
                    dy = plots[k,1]-plots[j,1]
                    if abs(dy)>radius:
                        continue
                    vx,vy = dx/gap,dy/gap
                    if softened(vx,vy,tol)>vmax:
                        continue
                    if velocity_error>0.:


                        dvx = plots[k,2]-plots[j,2]
                        dvy = plots[k,3]-plots[j,3]
                        if softened(dvx,dvy,beta*np.sqrt(2.)*velocity_error)>amax*gap:
                            continue
                        ux = vx-.5*(plots[k,2]+plots[j,2])
                        uy = vy-.5*(plots[k,3]+plots[j,3])
                        allowance = np.sqrt(tol*tol+.5*(beta*velocity_error)**2)
                        if softened(ux,uy,allowance)>.5*amax*gap:
                            continue
                    if last[j]>=0:
                        q = last[j]
                        old = path[j,q]
                        age = (p-q)*dt
                        du = vx-(plots[j,0]-plots[old,0])/age
                        dv = vy-(plots[j,1]-plots[old,1])/age
                        sd = sigma*np.sqrt((1./gap)**2+(1./age)**2+(1./gap+1./age)**2)
                        if softened(du,dv,beta*sd)>amax*gap:
                            continue
                    predecessor,scan,best = j,p,score[j]
            if predecessor>=0:
                score[k] += best
                last[k] = scan
                path[k,:t] = path[predecessor,:t]
    return score[start[n-1]:],path[start[n-1]:]


@njit(cache=True)
def prune(plots,score,path,min_plots):
    n,w = path.shape
    live = np.ones(n,np.bool_)
    for j in range(n):
        if np.sum(path[j]>=0)<min_plots:
            path[j,:-1] = -1
            score[j] = plots[path[j,-1],4]
    for _ in range(n):
        q,best = -1,-np.inf
        for j in range(n):
            if live[j] and score[j]>best:
                q,best = j,score[j]
        live[q] = False
        for j in range(n):
            if not live[j] or score[j]==plots[path[j,-1],4]:
                continue
            changed = False
            for h in range(w-1):
                if path[j,h]!=path[q,h]:
                    break
                if path[j,h]>=0:
                    changed = True
                    path[j,h] = -1
            if changed:
                if np.sum(path[j]>=0)<min_plots:
                    path[j,:-1] = -1
                score[j] = 0.
                for r in path[j]:
                    if r>=0:
                        score[j] += plots[r,4]


@njit(cache=True)
def smooth(plots,path,dt,sigma,velocity_error):
    weight = (sigma/velocity_error)**2
    out = np.empty((len(path),4))
    for j in range(len(path)):
        n,u,v = 0,0.,0.
        a,b,c,d = 0.,0.,0.,0.
        for l in range(path.shape[1]):
            k = path[j,l]
            if k<0:
                continue
            t = (l-path.shape[1]+1)*dt
            n += 1
            u += t
            v += t*t+weight
            a += plots[k,0]
            b += plots[k,1]
            c += t*plots[k,0]+weight*plots[k,2]
            d += t*plots[k,1]+weight*plots[k,3]
        det = n*v-u*u
        out[j,0],out[j,1] = (v*a-u*c)/det,(v*b-u*d)/det
        out[j,2],out[j,3] = (n*c-u*a)/det,(n*d-u*b)/det
    return out


class PlotDP:
    def __init__(self,S,seed=0,dt=.5,length=10,holes=4,min_plots=3,
                 beta=3.,amax=3.,expected=1000,read_limit=100):
        self.S,self.dt = S,dt
        self.length,self.holes,self.min_plots = length,holes,min_plots
        self.vmax = np.sqrt(2.)*S.vgrid[-1]
        self.sigma = (S.xgrid[1]-S.xgrid[0])/np.sqrt(12.)
        self.sigma_v = (S.vgrid[1]-S.vgrid[0])/np.sqrt(12.)
        self.beta,self.amax = beta,amax


        self.primary = gamma.isf(expected/(len(S.xgrid)*len(S.vgrid))**2,S.L)
        self.secondary = 3.*self.primary
        self.labeler = Labeler(dt)
        self.window = []
        self.limit = read_limit
        self.cut,self.sizes = [],[]

    def frame(self,Y):
        S = self.S
        F = pc.rdmaps(S,Y)
        m = np.ones((len(S.xgrid),len(S.xgrid)),bool)
        value,index = pc.vscan_nb(F,S.xgrid,S.xgrid,S.vgrid,m,*S.geo())
        i,j = np.where((value>=self.primary)&pc.regional_max(value))
        a,b = np.divmod(index[i,j],len(S.vgrid))
        self.window.append(np.column_stack((S.xgrid[i],S.xgrid[j],S.vgrid[a],S.vgrid[b],value[i,j])))
        self.window = self.window[-self.length:]
        self.sizes.append(len(i))
        if not len(i):
            self.cut.append(-1.e9)
            return self.labeler.emit(np.empty((0,4)),np.empty(0))
        plots = np.vstack(self.window)
        start = np.cumsum([0]+[len(z) for z in self.window],dtype=np.int64)
        score,path = form(plots,start,self.dt,self.holes,self.vmax,self.amax,self.sigma,self.beta,self.sigma_v)
        prune(plots,score,path,self.min_plots)
        order = np.argsort(-score,kind="stable")
        self.cut.append(float(score[order[self.limit]]-self.secondary) if len(order)>self.limit else -1.e9)
        use = order[:self.limit]
        points = smooth(plots,path[use],self.dt,self.sigma,self.sigma_v)
        return self.labeler.emit(points,score[use]-self.secondary)
