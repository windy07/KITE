import numpy as np
from numba import njit,prange
from scipy.optimize import linear_sum_assignment

import ps_core as pc


@njit(cache=True,inline="always")
def winner(old,x,y,k):

    v = old[x,y,k]
    ix = 0
    u = old[x-1,y,k]
    if u>v:
        v,ix = u,1
    u = old[x,y-1,k]
    if u>v:
        v,ix = u,2
    u = old[x-1,y-1,k]
    if u>v:
        v,ix = u,3
    return v,ix


@njit(cache=True)
def image_dp(images,m):
    nt,n,_ = images.shape
    pad = m//2
    new = np.full((n+2*pad,n+2*pad,m*m),-np.inf)
    old = new.copy()
    ptr = np.zeros((nt,n,n,m*m),np.uint8)
    for i in range(n):
        for j in range(n):
            old[i+pad,j+pad,:] = images[0,i,j]
    for t in range(1,nt):
        for i in range(n):
            for j in range(n):
                for k in range(m*m):
                    dx = k//m-pad
                    dy = k%m-pad
                    v,edge = winner(old,i+pad-dx,j+pad-dy,k)
                    ptr[t,i,j,k] = edge
                    new[i+pad,j+pad,k] = v+images[t,i,j]
        old,new = new,old
    return old[pad:pad+n,pad:pad+n,:].copy(),ptr


@njit(cache=True)
def trace_image(ptr,x,y,k,m):
    path = np.empty((len(ptr),2),np.int64)
    dx,dy = k//m-m//2,k%m-m//2
    for t in range(len(ptr)-1,-1,-1):
        path[t,0],path[t,1] = x,y
        edge = int(ptr[t,x,y,k])
        x = x-dx-(edge & 1)
        y = y-dy-(edge >> 1)
    return path


@njit(cache=True,parallel=True)
def radar_step(F,g,v,off,T,Rx,base,fc_c,dR,dnu,Rmax,old,new,pad,first):


    n,nv,L = len(g),len(v),len(T)
    nr,nd = F.shape[1]-1,F.shape[2]-1
    ptr = np.zeros((n,n,nv*nv//4),np.uint8)

    best = np.full((n,n,16),-np.inf)
    cell = np.zeros((n,n,16),np.uint16)
    for i in prange(n):
        row = np.empty((8,256))
        ix = np.empty((nv,L),np.int64)
        iy = np.empty((nv,L),np.int64)
        for j in range(n):
            for l in range(L):
                tx,ty = g[i]-T[l,0],g[j]-T[l,1]
                rx,ry = g[i]-Rx[l,0],g[j]-Rx[l,1]
                dt,dr = np.sqrt(tx*tx+ty*ty),np.sqrt(rx*rx+ry*ry)
                r = ((dt+dr-base[l])%Rmax)/dR
                h = min(int(r),nr-1)
                f = r-h
                for a in range(nd):
                    row[l,a] = (1.-f)*F[l,h,a]+f*F[l,h+1,a]
                bx = fc_c*(tx/dt+rx/dr)/dnu
                by = fc_c*(ty/dt+ry/dr)/dnu
                for a in range(nv):
                    ix[a,l] = int(((v[a]*bx)%nd)*1024.+.5)
                    iy[a,l] = int(((v[a]*by)%nd)*1024.+.5)
            for a in range(nv):
                x = np.int64(i)+pad-off[a]
                for b in range(nv):
                    k = a*nv+b
                    y = j+pad-off[b]


                    prior,edge = (0.,0) if first else winner(old,x,y,k)
                    value = 0.
                    for l in range(8):
                        d = ((ix[a,l]+iy[b,l]+512)>>10)&255
                        value += row[l,d]
                    new[i+pad,j+pad,k] = prior+value
                    ptr[i,j,k>>2] |= edge << (2*(k&3))
                    sector = 4*(a//(nv//4))+b//(nv//4)
                    if prior+value>best[i,j,sector]:
                        best[i,j,sector] = prior+value
                        cell[i,j,sector] = k
    return best,cell,ptr


def trace(history,i,j,k,off):
    n = len(history)+1
    result = np.empty((n,2),int)
    result[-1] = (i,j)
    dx,dy = off[k//len(off)],off[k%len(off)]
    for t in range(n-2,-1,-1):
        edge = (int(history[t][i,j,k>>2])>>(2*(k&3)))&3
        i,j = i-dx-(edge&1),j-dy-(edge>>1)
        result[t] = (i,j)
    return result


class Labeler:
    def __init__(self,dt):
        self.dt = dt
        self.previous = np.empty((0,6))
        self.serial = 0

    def emit(self,points,scores):
        n,m = len(self.previous),len(points)
        labels = np.zeros(m,int)
        if n and m:
            v = self.previous[:,3:5]
            projected = self.previous[:,1:3]+v*self.dt
            dx = np.linalg.norm(projected[:,None]-points[None,:,:2],axis=2)
            dv = np.linalg.norm(v[:,None]-points[None,:,2:],axis=2)
            ok = (dx<20.) & (dv<2.)
            ii,jj = linear_sum_assignment(np.where(ok,dx/20.+dv/2.,1e6))
            used = ok[ii,jj]
            labels[jj[used]] = self.previous[ii[used],0]
        new = labels==0
        count = np.count_nonzero(new)
        labels[new] = self.serial+np.arange(1,count+1)
        self.serial += count
        self.previous = np.column_stack((labels,points,scores))
        return self.previous


def centered_score(raw,n,L,states):
    shape = L*n
    r = np.maximum(1.,raw/shape)
    return shape*(r-1.-np.log(r))-np.log(states*30./.05)-(n-1)*np.log(4.)


class FourPredecessor:
    def __init__(self,S,seed=0,dt=.5,read_limit=100):
        self.S = S
        self.g = S.xgrid
        self.v = .5*(S.vgrid[1:]+S.vgrid[:-1])
        if S.L!=8 or S.Pz!=256 or len(self.v)!=44:
            raise ValueError("R10 IQ geometry required")
        step = self.g[1]-self.g[0]
        self.off = np.floor(self.v*dt/step).astype(np.int64)
        self.pad = int(max(-self.off[0],1+self.off[-1]))
        n = len(self.g)+2*self.pad
        self.old = np.full((n,n,len(self.v)**2),-np.inf,np.float32)
        self.new = self.old.copy()
        self.states = len(self.g)**2*len(self.v)**2
        self.history = []
        self.labeler = Labeler(dt)
        self.limit = read_limit
        self.frame_count = 0
        self.cut = []

    def frame(self,Y):
        self.frame_count += 1
        F = pc.rdmaps(self.S,Y)
        best,cell,ptr = radar_step(F,self.g,self.v,self.off,*self.S.geo()[:-1],
                                   self.old,self.new,self.pad,self.frame_count==1)
        self.new,self.old = self.old,self.new
        if self.frame_count>1:
            self.history.append(ptr)
        n = len(self.v)
        ids = np.argpartition(-best.ravel(),1023)[:1024]
        ids = ids[np.argsort(-best.ravel()[ids],kind="stable")]
        idx = np.column_stack(np.unravel_index(ids,best.shape))
        scores = centered_score(best.ravel()[ids],self.frame_count,self.S.L,self.states)
        positions = np.empty((self.limit,4))
        values = np.empty(self.limit)
        count = 0
        merged = set()
        cutoff = scores[-1]
        for (i,j,sector),score in zip(idx,scores):
            if count==self.limit:
                cutoff = score
                break
            k = int(cell[i,j,sector])
            x = np.array([self.g[i],self.g[j],self.v[k//n],self.v[k%n]])
            d = positions[:count]-x
            if np.any((np.hypot(d[:,0],d[:,1])<15.) & (np.hypot(d[:,2],d[:,3])<1.5)):
                continue
            path = trace(self.history,i,j,k,self.off)
            if len(path)>=5:
                prefix = path[:5].tobytes()
                if prefix in merged:
                    continue
                merged.add(prefix)
            positions[count] = x
            values[count] = score
            count += 1
        self.cut.append(float(cutoff))
        return self.labeler.emit(positions[:count],values[:count])
