import math
import numpy as np
from numba import njit


def noise_root(n, radius):
    roots=[]
    for step in (1,2):
        i=step*np.arange(-radius,radius+1)
        a=(i[:,None]-i[None,:])/4
        cov=np.sinc(a)/np.sinc(a/n)
        val,vec=np.linalg.eigh(cov)
        if val.min() < -1.e-10:
            raise ArithmeticError("Non-positive noise covariance")
        roots.append(vec*np.sqrt(np.maximum(val,0.)))
    return np.stack(roots)


def constants(S):

    j=np.arange(-4,5)
    ph=np.exp(2j*np.pi*np.outer(S.tp/S.Ts,np.r_[j,2*j])/S.Pz)
    p=np.array([S.fc/S.c-S.df/(2*S.c),S.dR,S.Ts,S.Pz])
    return noise_root(S.Nsc,2),noise_root(S.P,4),np.ascontiguousarray(ph),p


@njit(cache=True)
def signal(st,tx,rx,base,ci,cj,fr,fq,ph,p):
    acc=np.zeros((5,9),np.complex128)
    for m in range(64):
        k=m-31.5
        x=st[0]+st[2]*k*p[2]
        y=st[1]+st[3]*k*p[2]
        dist=math.hypot(x-tx[0],y-tx[1])+math.hypot(x-rx[0],y-rx[1])-base
        arg=2*math.pi*(cj*k/p[3]-p[0]*dist)
        z=complex(math.cos(arg),math.sin(arg))/64.
        for i in range(5):
            delta=(ci+(i-2)*fr-dist/p[1])/4
            delta-=256*math.floor(delta/256+.5)
            a=math.pi*delta
            sinc=1. if abs(a)<1.e-9 else math.sin(a)/(256*math.sin(a/256))

            if int(math.floor(((ci+(i-2)*fr-dist/p[1])/4)/256+.5))%2:
                sinc=-sinc
            for j in range(9):
                acc[i,j]+=sinc*z*ph[m,(fq-1)*9+j]
    return acc


@njit(cache=True)
def emit(M,r,d,a,b,c,z,l,tx,rx,base,simulation):
    st,amp,constants_,log=simulation
    sr,sq,ph,params=constants_
    fr=2 if a>2.25 else 1
    fq=2 if c>6.76 else 1
    ci=math.floor(r+.5)
    cj=math.floor(d+.5)
    sig=signal(st,tx,rx,base,ci,cj,fr,fq,ph,params)
    phase=2*math.pi*np.random.random()
    gain=amp*(.5+np.random.random())*complex(math.cos(phase),math.sin(phase))
    w=np.empty((5,9),np.complex128)
    for i in range(5):
        for j in range(9):
            w[i,j]=complex(np.random.randn(),np.random.randn())*math.sqrt(.5)
    mid=np.zeros((5,9),np.complex128)
    for i in range(5):
        for u in range(5):
            for j in range(9):
                mid[i,j]+=sr[fr-1,i,u]*w[u,j]
    ar,aq=a+.12*fr*fr,c+.12*fq*fq
    det=ar*aq-b*b
    if ar<=0 or aq<=0 or det<=1e-9*ar*aq:
        return
    log[l,:6]=z
    for i in range(5):
        ir=ci+fr*(i-2)
        dr=ir-r
        for j in range(9):
            jd=cj+fq*(j-4)
            dd=jd-d
            e=gain*sig[i,j]
            for u in range(9):
                e+=mid[i,u]*sq[fq-1,j,u]
            p=min(65535,math.floor(256*(e.real*e.real+e.imag*e.imag)))
            M[ir&1023,jd&255]=p
            h=i*9+j
            log[l,6+h]=p/256.
            log[l,51+h]=-.5*(aq*dr*dr-2*b*dr*dd+ar*dd*dd)/det
    log[l,96]=1.
