"""Shared tools. Spins are written as twice their value. Clebsch-Gordan tensors as in ../coarse/tree25.py."""
import time, pickle
from functools import lru_cache
from math import factorial as F, sqrt
import numpy as np, scipy.linalg as sl
from scipy.optimize import minimize
@lru_cache(None)
def cg(a,ma,b,mb,c):
    m=ma+mb
    if abs(m)>c or c<abs(a-b) or c>a+b: return 0.
    f=lambda x: F(x//2)
    pre=sqrt((c+1)*f(c+a-b)*f(c-a+b)*f(a+b-c)/f(a+b+c+2))*sqrt(f(c+m)*f(c-m)*f(a-ma)*f(a+ma)*f(b-mb)*f(b+mb)); s=0
    for k in range(0,a+b+c+2,2):
        d=[k,a+b-c-k,a-ma-k,b+mb-k,c-b+ma+k,c-a-mb+k]
        if min(d)>=0: s+=(-1)**(k//2)/np.prod([float(f(x)) for x in d])
    return pre*s
@lru_cache(None)
def cgt(a,b,c): return np.array([[[cg(a,a-2*i,b,b-2*j,c) if a-2*i+b-2*j==c-2*k else 0. for k in range(c+1)] for j in range(b+1)] for i in range(a+1)])
def join(P,Q):
    """{J: array(dim, multiplicity, 2J+1)} for two parts -> coupled; multiplicity index runs over (JP, JQ, mP, mQ)"""
    out={}
    for a in sorted(P):
        for b in sorted(Q):
            for c in range(abs(a-b),a+b+1,2):
                T=np.einsum('xpi,yqj,ijk->xypqk',P[a],Q[b],cgt(a,b,c),optimize=True); s=T.shape; out.setdefault(c,[]).append(T.reshape(s[0]*s[1],s[2]*s[3],s[4]))
    return {c:np.concatenate(v,1) for c,v in out.items()}
one=lambda j:{j:np.eye(j+1)[:,None,:]}
def chain(js):
    P=one(js[0])
    for j in js[1:]: P=join(P,one(j))
    return P
def ss(js,i,k):
    """S_i.S_k in the product basis"""
    def ops(j):
        m=np.arange(j,-j-1,-2)/2; s=j/2; p=np.diag(np.sqrt(s*(s+1)-m[1:]*(m[1:]+1)),1); return np.diag(m),p,p.T
    def at(o,q): return np.kron(np.kron(np.eye(int(np.prod([j+1 for j in js[:q]]))),o),np.eye(int(np.prod([j+1 for j in js[q+1:]]))))
    a,b=ops(js[i]),ops(js[k]); return at(a[0],i)@at(b[0],k)+(at(a[1],i)@at(b[2],k)+at(a[2],i)@at(b[1],k))/2
class Block:
    """parts: list of (key, factor, G) with G of shape (copies*m, n); K = sum factor * G^T (1 x Z[key]) G"""
    def __init__(s,name,n,parts): s.name,s.n,s.parts=name,n,parts
class Problem:
    """blocks, operator h (dict key -> matrix), projection of dicts on admissible counterterms; energy per site = scale * lowest eigenvalue"""
    def __init__(s,blocks,h,project,scale):
        s.B,s.h,s.project,s.scale=blocks,h,project,scale; s.keys=sorted(h); s.size=sum(h[k].size for k in s.keys)
    def vec(s,Y): return np.concatenate([Y[k].ravel() for k in s.keys])
    def unvec(s,x):
        out={}; o=0
        for k in s.keys: n=len(s.h[k]); out[k]=x[o:o+n*n].reshape(n,n); o+=n*n
        return out
    def matrix(s,b,Z):
        K=np.zeros((b.n,b.n))
        for key,f,G in b.parts:
            z=Z[key]; m=len(z); K+=f*(G.T@(z@G.reshape(-1,m,b.n)).reshape(-1,b.n))
        return (K+K.T)/2
    def low(s,x):
        Y=s.unvec(x); Z={k:s.h[k]+Y[k] for k in s.keys}; return min((sl.eigh(s.matrix(b,Z),eigvals_only=True,subset_by_index=[0,0])[0]*s.scale,str(b.name)) for b in s.B)
    def penalty(s,x,E,mult,sig):
        """augmented Lagrangian for max E subject to K(x) - E >= 0: -E + sig/2 sum |(Lambda/sig + E - K)_+|^2, E in units of energy per site"""
        Y=s.unvec(x); Z={k:s.h[k]+Y[k] for k in s.keys}; g={k:np.zeros_like(s.h[k]) for k in s.keys}; v=0; tr=0; s.new=[]
        for b,L in zip(s.B,mult):
            K=s.matrix(b,Z)*s.scale; K[np.diag_indices(b.n)]-=E
            if L is not None: K-=(L*(1/sig))@L.T
            else:
                if sl.lapack.dpotrf(K,lower=1)[1]==0: s.new.append(None); continue
            w,u=np.linalg.eigh(K); k=np.searchsorted(w,0)
            if k==0: s.new.append(None); continue
            d=-w[:k]; u=u[:,:k]; v+=sig/2*np.sum(d*d); tr+=sig*d.sum(); W=u*np.sqrt(sig*d); s.new.append(W)
            for key,f,G in b.parts:
                q=(G@W).reshape(-1,len(Z[key]),k); g[key]-=f*s.scale*np.einsum('iak,ibk->ab',q,q,optimize=True)
        return v,tr,g
def solve(P,x,sig=1e3,rounds=12,inner=300,save=None,tol=1e-7,E=None,limit=3600,grow=2.):
    """method of multipliers. After each round prints a valid bound (all blocks) and the energy of the approximate dual state"""
    t=time.time(); x=P.vec(P.project(P.unvec(x))); best=P.low(x)[0]; E=best if E is None else E; mult=[None]*len(P.B); print('start',best,flush=True); u=1.
    for r in range(rounds):
        def fun(z):
            y=P.vec(P.project(P.unvec(z[:-1]))); v,tr,g=P.penalty(y,z[-1]*u,mult,sig); return v-z[-1]*u,np.append(P.vec(P.project(g)),(tr-1)*u)
        q=minimize(fun,np.append(x,E/u),jac=True,method='L-BFGS-B',options=dict(maxiter=inner,maxcor=30,ftol=1e-15,gtol=1e-6))
        x=P.vec(P.project(P.unvec(q.x[:-1]))); E=q.x[-1]*u; fun(q.x); mult=list(P.new); low,name=P.low(x)
        print('round %d sig %.0e E %.7f  bound %.7f at %s  |grad| %.1e its %d %.0fs'%(r,sig,E,low,name,np.linalg.norm(q.jac),q.nit,time.time()-t),flush=True)
        if low>best:
            best=low
            if save: pickle.dump(dict(e=best,x=x),open(save,'wb'))
        if E-low<tol or time.time()-t>limit: break
        sig*=grow
    return x,best
