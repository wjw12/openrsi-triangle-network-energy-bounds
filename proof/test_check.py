"""Tests of check.py: known values, independent evaluation of the operators, changes that must be rejected.
test_check.py folder"""
import contextlib, io, itertools, json, sys, time
from fractions import Fraction
import numpy as np
import check
from check import *
t0=time.time(); folder=sys.argv[1]; c,lab,guess=load(folder); target=Fraction(c['target']); rng=np.random.default_rng(1)
def report(name,ok,detail=''): print('%s  %s  %s  (%.0f s)'%('pass' if ok else 'FAIL',name,detail,time.time()-t0),flush=True); assert ok,name
def rejected(f):
    try:
        with contextlib.redirect_stdout(io.StringIO()): f()
    except Rejected as e: return str(e)
    return None
ct=Counterterm(lab,guess)
# ---------------------------------------------------------------- independent operators on vectors, spins as tensor axes
def swap_axes(x,i,j): return np.swapaxes(x,i,j)
def ss(x,i,j): return swap_axes(x,i,j)/2-x/4
def proj(x,t,i,j): return (x-swap_axes(x,i,j))/2 if t==0 else (x+swap_axes(x,i,j))/2
full={}
def star_full(z,x,y):
    """Y as a 512 x 512 matrix"""
    if (z,x,y) not in full:
        M=np.zeros((512,512))
        for u in range(10): i=states(9,u); M[np.ix_(i,i)]=ct.on(z,x,y,u)/3./2**(FINE-2)
        full[z,x,y]=M
    return full[z,x,y]
def apply_star(x,M,axes):
    y=np.moveaxis(x,axes,range(9)); s=y.shape; return np.moveaxis((M@y.reshape(512,-1)).reshape(s),range(9),axes)
def star_term(x,centre,near,far,lx,ly,lf,lg):
    """Y(v;e) with the labels of the far sites from projectors on their pairs"""
    out=0
    for s,t in itertools.product((0,1),repeat=2): y=proj(proj(x,s,far[0][1],far[0][2]),t,far[1][1],far[1][2]); out=out+apply_star(y,star_full((lab.behind(s,*lf),lab.behind(t,*lg)),lx,ly),(centre,far[0][0],far[1][0])+near[0]+near[1])
    return out
def K(x,sv,sw):
    y=sum(ss(x,a,b) for a,b in BONDS)/3; return y+star_term(x,0,(V1,V2),(W1,W2),*sv,*sw)+star_term(x,0,(W1,W2),(V1,V2),*sw,*sv)
P=patterns(lab); e=0
for k in rng.integers(len(P),size=4):
    x=rng.normal(size=(2,)*13); y=K(x,*P[k]).ravel()
    for up in range(14):
        i=states(13,up); B=tree_matrix(ct,up,*P[k])/3./2**FINE; e=max(e,abs(B@x.ravel()[i]-y[i]).max())
report('matrices of the tree against a direct evaluation with projectors, all S^z',e<1e-10,'%.1e'%e)
e=0
for k in rng.integers(len(P),size=3):                                # total spin is conserved up to rounding, so S^z = 1/2 decides
    sv,sw=P[k]; low=[np.linalg.eigvalsh(tree_matrix(ct,up,sv,sw)/3./2**FINE)[0] for up in (7,8,9,13)]; e=max(e,low[0]-min(low))
report('S^z = 1/2 contains the lowest eigenvalue',e<1e-9,'%.1e'%e)
if lab.n==2 or lab.n==1:                                               # sum over the three arms on the real spins: v with sites 0,1,2; pairs behind them; for two labels also the pairs behind those
    n=21 if lab.n==2 else 9; x=rng.normal(size=(2,)*n).astype(np.float32 if n>9 else float); pair=lambda i:(3+2*i,4+2*i); behind=lambda c:(9+2*(c-3),10+2*(c-3)); tot=0; size=0
    for i in range(3):
        j,k=[q for q in range(3) if q!=i]; ax=(i,)+pair(i)+(j,)+pair(j)+(k,)+pair(k); inner=[q for a in (i,j,k) for q in pair(a)]
        if n==9: y=apply_star(x,star_full((0,0),(0,0),(0,0)),ax)
        else:
            y=0
            for l in itertools.product((0,1),repeat=6):
                w=x
                for t,q in zip(l,inner): w=proj(w,t,*behind(q))
                y=y+apply_star(w,star_full(l[:2],l[2:4],l[4:]).astype(np.float32),ax)
        tot=tot+y; size=max(size,abs(y).max())
    report('sum of Y over the three arms on a random state of %d spins'%n,abs(tot).max()<1e-5*size*10,'%.1e, one term %.1e'%(abs(tot).max(),size))
if lab.n==1:                                                            # sum over e of K_e = H on a network with shortest ring five and 15 spins (Petersen graph)
    V=[frozenset(q) for q in itertools.combinations(range(5),2)]; E=[(a,b) for a,b in itertools.combinations(V,2) if not a&b]; at=lambda v,*no:[q for q,d in enumerate(E) if v in d and q not in no]; other=lambda q,v:[u for u in E[q] if u!=v][0]
    x=rng.normal(size=(2,)*15); H=sum(ss(x,a,b) for v in V for a,b in itertools.combinations(at(v),2)); S=0
    for e in range(15):
        P13=[e]
        for v in E[e]:
            for a in at(v,e): P13+=[a]+at(other(a,v),a)
        assert len(set(P13))==13; z=np.moveaxis(x,P13,range(13)); y=np.stack([np.stack([K(z[...,i,j],*P[0]) for j in (0,1)],-1) for i in (0,1)],-2); S=S+np.moveaxis(y,range(13),P13)
    report('sum of K_e over the network of 15 spins equals H on a random state',abs(S-H).max()<1e-10*abs(H).max(),'%.1e'%(abs(S-H).max()/abs(H).max()))
# ---------------------------------------------------------------- known value without a counterterm: -1/2
zero=Counterterm(lab,lambda z,x,y,up:np.zeros((len(states(9,up)),)*2)); one=lambda ct,t:prove(ct,Fraction(t),(0,len(P)),False)
report('without counterterm: -0.5000001 proved, -0.4999999 not',rejected(lambda:one(zero,'-0.5000001')) is None and rejected(lambda:one(zero,'-0.4999999')) is not None)
# ---------------------------------------------------------------- changes that must be rejected
low=[]
for k,(sv,sw) in enumerate(P if len(P)<30 else [P[i] for i in rng.integers(len(P),size=30)]): low.append((np.linalg.eigvalsh(tree_matrix(ct,7,sv,sw)/3./2**FINE)[0],k,(sv,sw)))
m,_,worst=min(low); old=check.patterns; check.patterns=lambda l:[worst]
report('a target between the lowest eigenvalue and 1e-6 above it',rejected(lambda:prove(ct,Fraction(round((m+1e-6)*1e9),10**9),(0,1),False)) is not None and rejected(lambda:prove(ct,Fraction(round((m-1e-7)*1e9),10**9),(0,1),False)) is None,'lowest of the tested %.7f'%m)
big=Counterterm(lab,lambda z,x,y,up:1.05*guess(z,x,y,up)); report('counterterm multiplied by 1.05: valid, but the bound is worse',rejected(lambda:prove(big,target,(0,1),False)) is not None); check.patterns=old
def broken(change):
    ct2=object.__new__(Counterterm); ct2.__dict__.update(ct.__dict__); init=Counterterm.special
    try: Counterterm.special=staticmethod(change(init)); return rejected(lambda:Counterterm(lab,guess))
    finally: Counterterm.special=staticmethod(init)
report('wrong transport of one arm',broken(lambda f:(lambda T,i,arms,up:f(T,i,arms,up) if i<2 else transport(f(T,i,arms,up),up,arms_moved((0,2,1),(0,0,0))))) is not None)
report('average with a wrong weight',broken(lambda f:(lambda T,i,arms,up:f(T,i,arms,up)*(2 if i==1 else 1))) is not None)
sv,sw=P[0]; M=ct.Y[tuple(sorted((lab.behind(0,*sw[0]),lab.behind(0,*sw[1])))),sv[0],sv[1],5]; M[0,1]+=1;       # a matrix that the examined label choice uses
check.ct_on.cache_clear(); report('one entry of Y changed by 2^-42: the block is not symmetric',rejected(lambda:one(ct,c['target'])) is not None); M[0,1]-=1; check.ct_on.cache_clear()
for bad in ([[[0,1],[0,1]],[[1,1],[1,1]]],[[[1,1],[1,1]],[[0,0],[0,0]]]):
    if lab.n==2: report('wrong table of labels',rejected(lambda:Labels([0,1],bad)) is not None)
g=check.dpotrf
def wrong(*a,**k): L,i=g(*a,**k); L[len(L)//2,0]+=1e-3; return L,0
check.dpotrf=wrong; r=rejected(lambda:one(ct,c['target'])); check.dpotrf=g; report('wrong triangular factor',r is not None)
def huge(*a,**k): L,i=g(*a,**k); L[-1,0]=2.0**40; return L,0
check.dpotrf=huge; r=rejected(lambda:one(ct,c['target'])); check.dpotrf=g; report('triangular factor with a huge entry',r is not None,r)
print('all tests passed')
