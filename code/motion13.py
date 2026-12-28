import numpy as np
import kite_decoder as kd

_Q,_W=np.polynomial.legendre.leggauss(4)
J=np.array([[0.,-1.],[1.,0.]])
I=np.eye(2)


def transition(s,acc,dt):
    v=s[2:4]
    speed=np.linalg.norm(v)

    direction=v/max(speed,1.)
    unit_jac=(I-np.outer(direction,direction))/speed if speed>1. else I
    u=.5*dt*(_Q+1.)
    w=.5*dt*_W
    rot=np.cos(s[4]*u)[:,None,None]*I+np.sin(s[4]*u)[:,None,None]*J
    R=np.cos(s[4]*dt)*I+np.sin(s[4]*dt)*J
    A,B,C=np.einsum('km,mij->kij',np.stack([w,w*u,w*u*u]),rot)
    pos=s[:2]+A@v+acc*(B@direction)
    vel=R@(v+acc*dt*direction)
    D=np.eye(6)
    D[:2,2:4]=A+acc*B@unit_jac
    D[:2,4]=J@(B@v+acc*C@direction)
    D[:2,5]=B@direction
    D[2:4,2:4]=R@(I+acc*dt*unit_jac)
    D[2:4,4]=dt*J@vel
    D[2:4,5]=dt*R@direction
    return np.r_[pos,vel,s[4]],D


def add_latent(tk,sd):
    n,nx=tk["u"].shape
    if nx!=5:
        raise ValueError("The motion experiment excludes unknown link offsets")
    tk["accel"]=np.zeros(n)
    tk["cross"]=np.zeros((n,5))
    tk["avar"]=np.full(n,sd*sd,dtype=float)
    return tk


def initial(tk):

    return kd.join([add_latent(kd.take(tk,[0]),0.),add_latent(kd.take(tk,[0]),.5)])


def predict(tk,t):
    scale=np.r_[kd.SC,1.]
    state=kd.arcs(tk)
    for i in np.flatnonzero(tk["avar"]>0):
        a,D=transition(state[i],tk["accel"][i],t-tk["anc"][i])
        F=D*scale[None,:]/scale[:,None]
        P=np.empty((6,6))
        P[:5,:5]=tk["P"][i]
        P[:5,5]=P[5,:5]=tk["cross"][i]
        P[5,5]=tk["avar"][i]
        prior=F@P@F.T
        tk["a0"][i]=a
        tk["anc"][i]=t
        tk["u"][i]=0.
        tk["P"][i]=prior[:5,:5]
        tk["cross"][i]=prior[:5,5]


def conditional(tk):
    active=np.flatnonzero(tk["avar"]>0)
    prior=tk["P"][active]
    gain=np.linalg.solve(prior,tk["cross"][active,:,None])[:,:,0]
    return active,prior,gain


def update(tk,condition):
    active,prior,gain=condition


    post=tk["P"][active]
    correction=np.einsum("bi,bij,bj->b",gain,post-prior,gain)
    tk["accel"][active]+=np.sum(gain*tk["u"][active],axis=1)
    tk["avar"][active]+=correction
    tk["cross"][active]=np.einsum("bij,bj->bi",post,gain)
    if (tk["avar"][active]<-1.e-8).any():
        raise ArithmeticError("Negative conditional acceleration variance")
    tk["avar"][active]=np.maximum(0.,tk["avar"][active])
