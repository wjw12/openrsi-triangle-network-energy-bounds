"""Independent test of a 21-site solution in the product basis of 21 spins 1/2 (no conserved spins, no symmetry blocks).
verify21.py lanczos sol.pkl    lowest eigenvalue of K_v on all states with Sz=1/2 (contains every total spin)
verify21.py lattice sol.pkl    sum over v of K_v against H on a random vector of the periodic 24-site lattice; energy of that lattice"""
import sys, pickle, time, itertools
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from core import cgt
import tree21 as M
from geometry import triangles, other
def coup(P,Q,c):
    """couple two states given as arrays (dim, a+1), (dim', b+1)"""
    return np.einsum('xi,yj,ijk->xyk',P,Q,cgt(P.shape[1]-1,Q.shape[1]-1,c)).reshape(len(P)*len(Q),c+1)
half=np.eye(2); pair={j:coup(half,half,j) for j in (0,2)}
# order of the 13 sites: A1 A2 | pA1 pA2 (2+2) | e | B1 B2 | pB1 pB2 (2+2)
def side_state(p,q,t,u,w): return coup(pair[t],coup(pair[p],pair[q],u),w)           # sites 1 2 | p p | q q
def swap_side(T,first,n=13):
    """exchange the two sites of a side together with their pairs, on the leading axis"""
    s=list(range(n)); s[first:first+6]=[first+1,first,first+4,first+5,first+2,first+3]; sh=T.shape; return T.reshape((2,)*n+(-1,)).transpose(s+[n]).reshape(sh)
def operator(P,x):
    """h + Y on 13 sites, split by the number of up spins: list of (indices, matrix)"""
    Y=P.unvec(x); bits=np.array([bin(i).count('1') for i in range(2**13)]); idx=[np.where(bits==k)[0] for k in range(14)]; out=[np.zeros((len(i),)*2) for i in idx]
    for ((A,B),J) in P.keys:
        b=M.star_basis(A,B)[J]; Z=P.h[(A,B),J]+Y[(A,B),J]; V=np.zeros((2**13,len(b),J+1)); e=half
        for n,((t,u,w,a),(ta,ua,wa)) in enumerate(b):
            ya=np.einsum('xw,es,wsa->exa',side_state(B[0],B[1],t,u,w),e,cgt(w,1,a)).reshape(2**7,a+1)     # e, B
            V[:,n]=np.einsum('xw,ya,awj->xyj',side_state(A[0],A[1],ta,ua,wa),ya,cgt(a,wa,J)).reshape(2**13,J+1)
        copies=[V]
        if A[0]!=A[1]: copies+=[swap_side(v,0) for v in copies]
        if B[0]!=B[1]: copies+=[swap_side(v,7) for v in copies]
        for v in copies:
            for m in range(J+1):
                k=[q for q in range(14) if np.any(v[idx[q],:,m])]
                for q in k: W=v[idx[q],:,m]; out[q]+=W@Z@W.T
    return idx,out
def apply(op,psi,sites,n):
    """operator on the listed sites of an n-site vector (site 0 = most significant bit)"""
    rest=[s for s in range(n) if s not in sites]; perm=list(sites)+rest; T=psi.reshape((2,)*n).transpose(perm).reshape(2**13,-1); R=np.empty_like(T)
    for i,Z in zip(*op): R[i]=Z@T[i]
    return R.reshape((2,)*n).transpose(np.argsort(perm)).ravel()
def tree_sites(v,name):
    """for each site i of triangle v: the 13 sites in the order used here"""
    out=[]; two=lambda p,t:sorted(set(other(t,p))-{p}); 
    for i in sorted(v):
        w=other(v,i); A=sorted(set(v)-{i}); B=sorted(set(w)-{i}); out.append([name(z) for z in A+two(A[0],v)+two(A[1],v)+[i]+B+two(B[0],w)+two(B[1],w)])
    return out
if __name__=='__main__':
    P=pickle.load(open('tree21_problem.pkl','rb')); s=pickle.load(open(sys.argv[2],'rb')); t=time.time(); op=operator(P,s['x']); print('operator on 13 sites %.0fs, claimed'%(time.time()-t),s['e'],flush=True)
    v=triangles((1,0))[0]
    if sys.argv[1]=='lanczos':
        num={}; S=tree_sites(v,lambda z:num.setdefault(z,len(num))); assert len(num)==21; print(S)
        pop=np.array([bin(i).count('1') for i in range(2**21)],np.int8) if False else np.unpackbits(np.arange(2**21,dtype='>u4').view(np.uint8).reshape(-1,4),axis=1).sum(1); I=np.where(pop==10)[0]; cnt=[0]
        def f(q):
            z=np.zeros(2**21); z[I]=q.ravel(); cnt[0]+=1; return sum(apply(op,z,s,21) for s in S)[I]
        w=eigsh(LinearOperator((len(I),)*2,matvec=f,dtype=float),k=1,which='SA',tol=1e-7,ncv=30,maxiter=20)[0] if False else None
        q=np.random.default_rng(0).normal(size=len(I)); q/=np.linalg.norm(q); a=[];b=[];old=0*q
        for n in range(int(sys.argv[3]) if len(sys.argv)>3 else 120):
            r=f(q)-(b[-1]*old if b else 0); a.append(q@r); r-=a[-1]*q; b.append(np.linalg.norm(r)); old,q=q,r/b[-1]
            if n%20==19: print(n+1,'lowest Lanczos value * 2/3 = %.8f  %.0fs'%(np.linalg.eigvalsh(np.diag(a)+np.diag(b[:-1],1)+np.diag(b[:-1],-1))[0]*2/3,time.time()-t),flush=True)
    else:
        from ceiling import hnf, fits, reduce, shortest, CL
        T=[T for T in hnf(8) if fits(CL['tree 21'],T)][0]; print('24-site lattice, shortest vectors',shortest(T)); num={}; cells=[(u,w) for u in range(0,16) for w in range(0,16) if (u%2 or w%2)]
        for p in cells: num.setdefault(reduce(p,T),len(num))
        assert len(num)==24; name=lambda z:num[reduce(z,T)]; tri={}
        for p in cells:
            for q in triangles(p): tri.setdefault(frozenset(map(name,q)),q)
        assert len(tri)==16; bonds=[b for q in tri for b in itertools.combinations(sorted(q),2)]; assert len(set(bonds))==48
        n=24; psi=np.random.default_rng(1).normal(size=2**n); psi/=np.linalg.norm(psi)
        def H(x):
            y=np.zeros_like(x)
            for i,j in bonds: X=x.reshape(2**i,2,2**(j-i-1),2,-1); Y=y.reshape(X.shape); Y-=.25*X; Y+=.5*X.transpose(0,3,2,1,4)
            return y
        Hp=H(psi); R=np.zeros_like(psi); sites=[S for q in tri.values() for S in tree_sites(q,name)]; assert all(len(set(S))==13 for S in sites); a,b=map(int,sys.argv[3].split(':')) if len(sys.argv)>3 else (0,48)
        for k in range(a,b): R+=apply(op,psi,sites[k],n)
        if (a,b)==(0,48): print('norm of H psi',np.linalg.norm(Hp),' norm of (sum K_v - H) psi',np.linalg.norm(R-Hp),'%.0fs'%(time.time()-t)); D=0*psi
        # control: without the counterterms' partners the sum must not vanish
        else: print('partial sum over',a,b,': distance from H psi',np.linalg.norm(R-Hp))
