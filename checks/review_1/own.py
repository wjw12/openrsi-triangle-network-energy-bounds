"""Referee's own construction of the counterterm Y and of K_v, from PROOF.md and the stored integers. No import from check21.py.
Conventions taken from the certificate format: order of basis vectors, norms of the primitive integer vectors, scaling 2^-(bits+f+f')."""
import itertools, json
from fractions import Fraction
from functools import lru_cache
from math import comb, factorial, gcd, sqrt
import numpy as np
CERT='../../proof/ring6/certificate'
BITS=json.load(open(CERT+'/certificate.json'))['bits']; STOREDK=dict(np.load(CERT+'/coefficients.npz'))
def fuse(a,b): return range(abs(a-b),a+b+1,2)
@lru_cache(None)
def cg(a,b,c):
    """standard Clebsch-Gordan tensor [i,j,k], doubled spins, index i <-> m = a-2i (Racah formula, Condon-Shortley phases)"""
    f=factorial; T=np.zeros((a+1,b+1,c+1)); j1,j2,J=Fraction(a,2),Fraction(b,2),Fraction(c,2)
    for i in range(a+1):
        for j in range(b+1):
            m1=j1-i; m2=j2-j; M=m1+m2
            if abs(M)>J: continue
            pre=Fraction((c+1)*f(int(J+j1-j2))*f(int(J-j1+j2))*f(int(j1+j2-J)),f(int(j1+j2+J+1)))*f(int(J+M))*f(int(J-M))*f(int(j1-m1))*f(int(j1+m1))*f(int(j2-m2))*f(int(j2+m2)); s=Fraction(0)
            for k in range(0,a+b+2):
                d=[k,int(j1+j2-J)-k,int(j1-m1)-k,int(j2+m2)-k,int(J-j2+m1)+k,int(J-j1-m2)+k]
                if min(d)<0: continue
                s+=Fraction((-1)**k,np.prod([f(x) for x in d],dtype=object))
            T[i,j,int(J-M)]=sqrt(pre)*float(s)
    return T
@lru_cache(None)
def N2(a,b,c):
    """norm of the primitive integer highest-weight vector of spin c in a x b, in the basis of symmetrised strings (norm of |a,i> = comb(a,i))"""
    s=(a+b-c)//2; v=[Fraction(1)]
    for i in range(s): v.append(-v[-1]*Fraction(b-s+i+1,a-i))
    L=1
    for x in v: L=L*x.denominator//gcd(L,x.denominator)
    v=[int(x*L) for x in v]; g=0
    for x in v: g=gcd(g,x)
    return sum((x//g)**2*comb(a,i)*comb(b,s-i) for i,x in enumerate(v))
TYPES=[(0,0,1),(0,0,-1),(2,0,0),(2,2,1),(2,2,-1)]
def parity(t,u,p,q): return (-1)**((2-t)//2)*(-1)**((p+q-u)//2)
def side(T):
    p,q,s=T; return [(t,u,w) for t in (0,2) for u in fuse(p,q) if s==0 or parity(t,u,p,q)==s for w in fuse(t,u)]
def arm(T): return [(t,u,w,a) for t,u,w in side(T) for a in fuse(w,1)]
def star_basis(A,B):
    out={}
    for y in arm(B):
        for x in side(A):
            for J in fuse(y[3],x[2]): out.setdefault(J,[]).append((y,x))
    return out
def norm(A,B,J,y,x): return N2(1,1,y[0])*N2(B[0],B[1],y[1])*N2(y[0],y[1],y[2])*N2(y[2],1,y[3])*N2(1,1,x[0])*N2(A[0],A[1],x[1])*N2(*x)*N2(y[3],x[2],J)
half_log=lambda n:(n.bit_length()-1)//2
def side_state(T,x,swapped):
    """normalised ((s1 s2)t (p q)u)w, legs s1 s2 p q | w; swapped: the two sites exchanged together with their pairs"""
    v=np.einsum('abt,pqu,tuw->abpqw',cg(1,1,x[0]),cg(T[0],T[1],x[1]),cg(*x)); return v.transpose(1,0,3,2,4) if swapped else v
def kinds(p,q):
    """types of a side with pair spins p, q and whether the canonical vectors must be swapped"""
    if (p,q)==(0,0): return [(TYPES[0],False),(TYPES[1],False)]
    if (p,q)==(2,2): return [(TYPES[3],False),(TYPES[4],False)]
    return [(TYPES[2],(p,q)==(0,2))]
@lru_cache(None)
def X(PB,PA):
    """X on the 13-site tree with pairs as spins PB=(p,q) of side B and PA of side A; legs (s1 s2 p q)_B e (s1 s2 p q)_A"""
    dB=4*(PB[0]+1)*(PB[1]+1); dA=4*(PA[0]+1)*(PA[1]+1); D=dB*2*dA; out=np.zeros((D,D))
    for A,swA in kinds(*PA):
        for B,swB in kinds(*PB):
            if TYPES.index(A)>TYPES.index(B): continue
            for J,b in star_basis(A,B).items():
                k=STOREDK['%d%d_%d'%(TYPES.index(A),TYPES.index(B),J)].astype(float); n=[norm(A,B,J,y,x) for y,x in b]; f=[half_log(x) for x in n]
                c=k*np.array([[sqrt(n[i]*n[j])*2.0**-(BITS+f[i]+f[j]) for j in range(len(n))] for i in range(len(n))])
                V=np.stack([np.einsum('xw,wea,yv,avj->xeyj',side_state(B,y[:3],swB).reshape(dB,-1),cg(y[2],1,y[3]),side_state(A,x,swA).reshape(dA,-1),cg(y[3],x[2],J)).reshape(D,J+1) for y,x in b],1)
                for m in range(J+1): out+=V[:,:,m]@c@V[:,:,m].T
    return out
@lru_cache(None)
def Y(PB,PA):
    dB=4*(PB[0]+1)*(PB[1]+1); dA=4*(PA[0]+1)*(PA[1]+1); Xs=X(PA,PB).reshape(dA,2,dB,dA,2,dB).transpose(2,1,0,5,4,3).reshape(dB*2*dA,-1); return X(PB,PA)-Xs
SP=np.array([[0,1],[0,0]]); SZ=np.diag([.5,-.5])
def heis(n,i,j):
    """S_i.S_j on n spins 1/2"""
    def op(o,k):
        r=np.eye(1)
        for q in range(n): r=np.kron(r,o if q==k else np.eye(2))
        return r
    return op(SZ,i)@op(SZ,j)+.5*(op(SP,i)@op(SP.T,j)+op(SP.T,i)@op(SP,j))
@lru_cache(None)
def Z(PB):
    """(h_v + h_w)/6 + Y(i; v, w) with the pairs of side A (triangle v) as raw spins: legs (s1 s2 p q)_B e (s1 s2)_A (r1 r2)(r3 r4)_A"""
    dB=4*(PB[0]+1)*(PB[1]+1); D=dB*2*4*16; out=np.zeros((D,D))
    for pa in itertools.product((0,2),repeat=2):
        W=np.einsum('abp,cdq->abcdpq',cg(1,1,pa[0]),cg(1,1,pa[1])).reshape(16,-1); E=np.kron(np.eye(dB*8),W); out+=E@Y(PB,pa)@E.T
    hw=sum(heis(3,i,j) for i,j in ((0,1),(0,2),(1,2)))/6      # s1B s2B e  and  e s1A s2A
    T=np.kron(np.eye(dB//4),hw).reshape(dB//4,2,2,2,dB//4,2,2,2).transpose(1,2,0,3,5,6,4,7).reshape(dB*2,dB*2); out+=np.kron(T,np.eye(64))
    out+=np.kron(np.eye(dB),np.kron(hw,np.eye(16))); return out
def K_apply(PQ):
    """matvec of K_v in the class of outer pair spins PQ=((P0,Q0),(P1,Q1),(P2,Q2)); axes per arm: c a b P Q"""
    shape=[]
    for p,q in PQ: shape+=[2,2,2,p+1,q+1]
    ax=lambda i:dict(c=5*i,a=5*i+1,b=5*i+2,P=5*i+3,Q=5*i+4); perms=[]
    for i in range(3):
        j,k=[x for x in range(3) if x!=i]; I,Jx,Kx=ax(i),ax(j),ax(k); act=[I['a'],I['b'],I['P'],I['Q'],I['c'],Jx['c'],Kx['c'],Jx['a'],Jx['b'],Kx['a'],Kx['b']]; perms.append(act+[x for x in range(15) if x not in act])
    def f(v):
        T=v.reshape(shape); R=np.zeros_like(T)
        for i in range(3):
            z=Z(PQ[i]); t=T.transpose(perms[i]); s=t.shape; R+=(z@t.reshape(len(z),-1)).reshape(s).transpose(np.argsort(perms[i]))
        return R.ravel()
    return f,int(np.prod(shape))
