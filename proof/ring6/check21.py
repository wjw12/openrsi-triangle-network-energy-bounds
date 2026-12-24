#!/usr/bin/env python3
"""Proof, in integer arithmetic, of a lower bound on the ground-state energy per site of the spin-1/2 Heisenberg
antiferromagnet H = sum_<ij> S_i.S_j on every network of corner-sharing triangles without rings of fewer than six triangles. The argument is in PROOF.md,
whose section numbers are used below; section 1 tests the counting of section 1 there on the kagome lattice. Spins are twice their value. Floating-point numbers appear only as a guess of a
triangular factor, which is rounded and tested exactly, and as containers of integers below 2^53.
Usage: check21.py folder"""
import itertools, json, os, sys, time, hashlib
from fractions import Fraction
from functools import lru_cache
from math import comb, gcd, isqrt, lcm
import numpy as np
from scipy.linalg.lapack import dpotrf
class Rejected(Exception): pass
def require(ok,what):
    if not ok: raise Rejected(what)
# ------------------------------------------------------------ section 1: lattice
STEPS=[(1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)]
is_site=lambda p:bool(p[0]%2 or p[1]%2)
def triangles(p):
    near=[q for q in ((p[0]+a,p[1]+b) for a,b in STEPS) if is_site(q)]
    out=[frozenset((p,a,b)) for a,b in itertools.combinations(near,2) if (a[0]-b[0],a[1]-b[1]) in STEPS]
    require(len(near)==4 and len(out)==2 and out[0]&out[1]=={p},'a site is not in exactly two triangles'); return out
def other(t,p):
    (w,)=[x for x in triangles(p) if x!=t]; return w
def reduced(s):
    a,b=min(s); return frozenset((x-(a-a%2),y-(b-b%2)) for x,y in s)
def check_geometry():
    """each bond in one triangle; K_v = h_v/2 + sum_i h_vi/6 + sum_i Y(i; v, v_i) summed over all triangles v gives H"""
    cell=[(1,0),(0,1),(1,1)]; T={reduced(t) for p in cell for t in triangles(p)}; require(len(T)==2,'two triangles per cell'); energy={t:Fraction(0) for t in T}; count={}; reach=0
    for v in T:
        sites=list(v); energy[v]+=Fraction(1,2)
        for i in v:
            w=other(v,i); energy[reduced(w)]+=Fraction(1,6); sites+=[x for x in w if x!=i]
            d=(i[0]-i[0]%2,i[1]-i[1]%2); mv=lambda t:frozenset((x-d[0],y-d[1]) for x,y in t); k=((i[0]%2,i[1]%2),mv(v),mv(w)); count[k]=count.get(k,0)+1
            for c in w-{i}: sites+=[x for x in other(w,c) if x!=c]
        require(len(sites)==len(set(sites))==21,'21 distinct sites'); reach=max([reach]+[abs(a-b) for p in sites for q in sites for a,b in zip(p,q)])
    require(set(energy.values())=={1},'the energies do not add up to H')
    require(all(count[k]==1 and count.get((k[0],k[2],k[1]))==1 for k in count) and len(count)==6,'the counterterms at a site do not occur once for each order of its two triangles')
    bonds={reduced(b) for p in cell for t in triangles(p) for b in map(frozenset,itertools.combinations(t,2))}; require(len(bonds)==6,'six bonds per cell, three in each of the two triangles')
    print('section 1: sum of K_v = H, 21 distinct sites; periodic boxes of L x L cells, L >=',reach//2+1)
# ------------------------------------------------------------ exact products
PRIME=2**23-15
def compare(P,X,W):
    """guard against a faulty library: P = X W on a random vector modulo a prime"""
    require((P==np.rint(P)).all(),'matrix product'); r=np.random.default_rng(P.size).integers(0,PRIME,P.shape[1]); app=lambda M,x:(M.astype(np.int64)%PRIME*x%PRIME).sum(1)%PRIME
    require((app(P,r)==app(X,app(W,r))).all(),'matrix product'); return P
def digits(a):
    require(a.dtype==object or a.dtype==np.int64 and (a.size==0 or max(int(a.max()),-int(a.min()))<2**62),'range of an integer matrix'); out=[]
    while (a!=0).any(): r=((a+2**19)&(2**20-1))-2**19; out.append(r.astype(np.float64)); a=(a-r)>>20
    return out
def multiply(a,b):
    require(a.shape[1]<=2**13,'inner dimension'); parts={}; db=digits(b)
    for i,x in enumerate(digits(a)):
        for j,y in enumerate(db): parts[i+j]=parts.get(i+j,0)+compare(x@y,x,y).astype(np.int64)
    out=np.zeros((a.shape[0],b.shape[1]),object)
    for k in range(max(parts,default=-1),-1,-1): out=out*2**20+parts.get(k,0)
    return out
# ------------------------------------------------------------ section 2: coupled spins
def fuse(a,b): return range(abs(a-b),a+b+1,2)
@lru_cache(None)
def coupling(a,b,c):
    s=(a+b-c)//2; top=[Fraction(1)]
    for i in range(1,s+1): top.append(-top[-1]*Fraction(b-s+i,a-i+1))
    scale=lcm(*(x.denominator for x in top)); top=[int(x*scale) for x in top]; top=[x//gcd(*top) for x in top]; C=np.zeros((a+1,b+1,c+1),np.int64)
    for k in range(c+1):
        for i in range(a+1):
            j=s+k-i
            if 0<=j<=b: C[i,j,k]=sum(top[i-p]*comb(i,p)*comb(j,k-p) for p in range(k+1) if 0<=i-p<=s)
    weight=np.array([[comb(a,i)*comb(b,j) for j in range(b+1)] for i in range(a+1)],object); norm=int((C[:,:,0].astype(object)**2*weight).sum())
    gram=np.einsum('ijk,ijl,ij->kl',C.astype(object),C.astype(object),weight); require((gram==norm*np.diag([comb(c,k) for k in range(c+1)])).all(),'coupling of two spins')
    raised=[[(a-i)*(C[i+1,j] if i<a else 0*C[i,j])+(b-j)*(C[i,j+1] if j<b else 0*C[i,j]) for j in range(b+1)] for i in range(a+1)]
    wanted=np.zeros_like(C); wanted[:,:,1:]=C[:,:,:-1]*(c-np.arange(1,c+1)+1); require((np.array(raised)==wanted).all(),'the coupled states are not a multiplet'); return C,norm
def weights(js):
    w=np.ones(1,np.int64)
    for j in js: w=np.multiply.outer(w,[comb(j,k) for k in range(j+1)]).ravel()
    return w
N2=lambda a,b,c:coupling(a,b,c)[1]
C2=lambda a,b,c:coupling(a,b,c)[0]
TYPES=[(0,0,1),(0,0,-1),(2,0,0),(2,2,1),(2,2,-1)]
@lru_cache(None)
def sign(t,u,p,q):
    """parity of |(s1 s2)t,(p q)u> under the exchange of 1 and 2 together with p = q"""
    e=(-1)**((2-t)//2)*(-1)**((p+q-u)//2); A,B=C2(1,1,t),C2(p,q,u)
    require((np.multiply.outer(A.transpose(1,0,2),B.transpose(1,0,2))==e*np.multiply.outer(A,B)).all(),'exchange parity'); return e
@lru_cache(None)
def side(T):
    p,q,s=T; return [(t,u,w) for t in (0,2) for u in fuse(p,q) if s==0 or sign(t,u,p,q)==s for w in fuse(t,u)]
@lru_cache(None)
def arm(T): return [(t,u,w,a) for t,u,w in side(T) for a in fuse(w,1)]
def side_norm(T,x): return N2(1,1,x[0])*N2(T[0],T[1],x[1])*N2(*x)
def arm_norm(T,y): return side_norm(T,y[:3])*N2(y[2],1,y[3])
@lru_cache(None)
def star_basis(A,B):
    out={}
    for y in arm(B):
        for x in side(A):
            for J in fuse(y[3],x[2]): out.setdefault(J,[]).append((y,x))
    return out
def star_norm(A,B,J): return [arm_norm(B,y)*side_norm(A,x)*N2(y[3],x[2],J) for y,x in star_basis(A,B)[J]]
def side_vector(T,x):
    """legs s1 s2 p q | w"""
    return np.einsum('abt,pqu,tuw->abpqw',C2(1,1,x[0]),C2(T[0],T[1],x[1]),C2(*x))
@lru_cache(None)
def star_vectors(A,B):
    """13-site tree, legs (s1 s2 p q) of side B, e, (s1 s2 p q) of side A: {J: integer matrix, one column per basis vector, highest weight}"""
    sa={x:side_vector(A,x).reshape(-1,x[2]+1) for x in side(A)}; sb={x:side_vector(B,x).reshape(-1,x[2]+1) for x in side(B)}; w=weights((1,1,B[0],B[1],1,1,1,A[0],A[1])); out={}
    for J,b in star_basis(A,B).items():
        V=np.array([np.einsum('xw,wea,yv,av->xey',sb[y[:3]],C2(y[2],1,y[3]),sa[x],C2(y[3],x[2],J)[:,:,0],optimize=True).ravel() for y,x in b]).T
        require(np.abs(V).max()<2**20,'size'); G=multiply(V.T,w[:,None]*V); require((G==np.diag(np.array(star_norm(A,B,J),object))).all(),'the basis of the 13-site tree is not orthogonal'); out[J]=V
    return out
# ------------------------------------------------------------ section 3: counterterm
STORED=[(A,B) for i,A in enumerate(TYPES) for B in TYPES[i:]]
half_log=lambda n:(n.bit_length()-1)//2
def name(A,B,J): return '%d%d_%d'%(TYPES.index(A),TYPES.index(B),J)
@lru_cache(None)
def exchange(A,B,J):
    """<alpha| Pi |gamma>, alpha in the basis (A,B), gamma in (B,A); Pi exchanges the contents of the two sides"""
    V,W=star_vectors(A,B)[J],star_vectors(B,A)[J]; da=4*(A[0]+1)*(A[1]+1); db=4*(B[0]+1)*(B[1]+1); w=weights((1,1,B[0],B[1],1,1,1,A[0],A[1]))
    return multiply(V.T,w[:,None]*W.reshape(da,2,db,-1).transpose(2,1,0,3).reshape(len(V),-1))
class Counterterm:
    """X = sum |alpha> k 2^-(bits+f_alpha+f_beta) <beta| on the stored sectors, Y = X - Pi X Pi"""
    def __init__(s,stored,bits):
        s.norm={(A,B,J):star_norm(A,B,J) for A in TYPES for B in TYPES for J in star_basis(A,B)}; f={k:[half_log(n) for n in v] for k,v in s.norm.items()}; F=max(map(max,f.values())); s.unit=2**(bits+2*F); s.Y={}
        for k,n in s.norm.items(): s.Y[k]=np.zeros((len(n),)*2,object)
        for A,B in STORED:
            for J in star_basis(A,B):
                k=stored[name(A,B,J)]; n=s.norm[A,B,J]; require(k.dtype==np.int64 and k.shape==(len(n),)*2 and (k==k.T).all(),'stored coefficients')
                g=np.array([2**(F-e) for e in f[A,B,J]],object); x=k.astype(object)*g[:,None]*g[None,:]; m=np.array(n,object); s.Y[A,B,J]+=x*m[:,None]*m[None,:]; R=exchange(B,A,J); s.Y[B,A,J]-=multiply(multiply(R,x),R.T)
        for (A,B,J),n in s.norm.items():                                  # test on the finished matrices: Pi Y Pi = -Y
            m=s.norm[B,A,J]; D=lcm(*m); d=np.array([D//x for x in m],object); R=exchange(A,B,J)
            require((multiply(multiply(R*d[None,:],s.Y[B,A,J]),(R*d[None,:]).T)==-D**2*s.Y[A,B,J]).all() and (s.Y[A,B,J]==s.Y[A,B,J].T).all(),'Y is not odd under the exchange of the two sides')
def spin_product(V,js,i,k):
    """4 S_i.S_k applied to the columns of V; |a,k>: S+ |a,k> = (a-k+1)|a,k-1>, S- |a,k> = (k+1)|a,k+1>, coefficients are given in this basis"""
    T=V.reshape([j+1 for j in js]+[-1])
    def op(T,ax,kind):
        a=js[ax]; T=np.moveaxis(T,ax,0); R=np.zeros_like(T)
        for q in range(a+1):
            if kind=='z': R[q]=(a-2*q)*T[q]
            elif kind=='+' and q>0: R[q-1]=(a-q+1)*T[q]
            elif kind=='-' and q<a: R[q+1]=(q+1)*T[q]
        return np.moveaxis(R,0,ax)
    return (op(op(T,i,'z'),k,'z')+2*op(op(T,i,'+'),k,'-')+2*op(op(T,i,'-'),k,'+')).reshape(V.shape)
ROUND=44; FINE=44
def rounded(ct,A,B):
    """Z = (h_v + h_v')/6 + Y = sum |alpha> z <beta|, z rounded to multiples of 2^-(ROUND+g_alpha+g_beta); returns integers and a bound on the norm of the error"""
    out={}; loss=Fraction(0); js=(1,1,B[0],B[1],1,1,1,A[0],A[1]); w=weights(js)
    for J,V in star_vectors(A,B).items():
        H=sum(spin_product(V,js,i,k) for i,k in ((0,1),(0,4),(1,4),(5,6),(4,5),(4,6))); h=multiply(V.T,w[:,None]*H); require((h==h.T).all(),'energy'); n=ct.norm[A,B,J]; Y=ct.Y[A,B,J]; z=np.zeros((len(n),)*2,np.int64)
        for i in range(len(n)):
            for j in range(i+1):
                q=(Fraction(int(h[i,j]),24)+Fraction(int(Y[i,j]),ct.unit))*Fraction(2**(ROUND+half_log(n[i])+half_log(n[j])),n[i]*n[j]); z[i,j]=z[j,i]=q.__floor__()
        require(np.abs(z).max()<2**52,'size of z'); out[J]=z; loss=max(loss,sum(Fraction(x,4**half_log(x)) for x in n)/2**ROUND)
    return out,loss
# ------------------------------------------------------------ section 4: positivity
def prove_positive(B,error):
    n=len(B); require((B==B.T).all(),'the block is not symmetric'); A=np.ldexp(B.astype(np.float64),-FINE); A[np.arange(n),np.arange(n)]-=2.0**-29
    L,info=dpotrf(A,lower=1,clean=1,overwrite_a=1)
    if info: return False
    L*=2.0**22; U=np.rint(L); V=np.rint((L-U)*2.0**20); del L,A
    require(max(np.max(np.sum(U*U,1)),n*np.max(np.abs(V))**2)<2.0**52,'size of the triangular factor'); UU,UV,VV=U@U.T,U@V.T,V@V.T
    q=2**23-15; r=np.random.default_rng(n).integers(0,q,n); app=lambda M,x:(M.astype(np.int64)%q*x%q).sum(1)%q
    for P,X,W in ((UU,U,U),(UV,U,V),(VV,V,V)): require((app(P,r)==app(X,app(W.T,r))).all(),'matrix product')
    R=B-UU.astype(np.int64); require(int(np.max(np.abs(B)))<2**56 and int(np.max(np.abs(R)))<2**42,'the remainder is too large'); R=R*2**20-(UV+UV.T).astype(np.int64)-(VV.astype(np.int64)>>20)
    if np.max(np.abs(R))>=2**63//(2*n): return False
    d=R.diagonal().copy(); R[np.arange(n),np.arange(n)]=0; return bool((d-np.abs(R).sum(1)>n+2**20*error).all())
# ------------------------------------------------------------ section 5: the 21-site tree
@lru_cache(None)
def recoupling(i,ai,tj,uj,tk,uk,S):
    """scalar products of integer vectors of the spins a_i; t_j u_j s_j; t_k u_k s_k with total spin S.
    here: arms coupled in the order ((a1 a2)J12 a3)S with a=((t u)w s); there: ((a_i ((s_j s_k)t',(t_j t_k)u')w')J (u_j u_k)U)S"""
    A=[(w,a) for w in fuse(tj,uj) for a in fuse(w,1)]; B=[(w,a) for w in fuse(tk,uk) for a in fuse(w,1)]; one=lambda t,u,x:np.einsum('tuw,wsa->tusa',C2(t,u,x[0]),C2(x[0],1,x[1])); ta={x:one(tj,uj,x) for x in A}; tb={x:one(tk,uk,x) for x in B}
    here=[];nh=[];V=[];there=[];nt=[];W=[]; m=np.add.outer(np.add.outer(ai-2*np.arange(ai+1),np.add.outer(np.add.outer(tj-2*np.arange(tj+1),uj-2*np.arange(uj+1)),[1,-1])),np.add.outer(np.add.outer(tk-2*np.arange(tk+1),uk-2*np.arange(uk+1)),[1,-1])).ravel()==S
    for x in A:
        for y in B:
            a=[x[1],y[1]]; a.insert(i,ai)
            for J in fuse(a[0],a[1]):
                if S not in fuse(J,a[2]): continue
                c=np.moveaxis(np.einsum('abJ,Jc->abc',C2(a[0],a[1],J),C2(J,a[2],S)[:,:,0]),i,0); V.append(np.einsum('iab,tusa,vwrb->ituSvwr'.replace('S','s'),c,ta[x],tb[y],optimize=True).ravel()[m]); here.append((x,y,J)); nh.append(N2(tj,uj,x[0])*N2(x[0],1,x[1])*N2(tk,uk,y[0])*N2(y[0],1,y[1])*N2(a[0],a[1],J)*N2(J,a[2],S))
    for t in (0,2):
        for u in fuse(tj,tk):
            for w in fuse(t,u):
                C=np.einsum('srt,Tvu,tuw->sTrvw',C2(1,1,t),C2(tj,tk,u),C2(t,u,w),optimize=True)
                for J in fuse(ai,w):
                    for U in fuse(uj,uk):
                        if S in fuse(J,U): W.append(np.einsum('iwJ,xyU,JU,sTrvw->iTxsvyr',C2(ai,w,J),C2(uj,uk,U),C2(J,U,S)[:,:,0],C,optimize=True).ravel()[m]); there.append((t,u,w,J,U)); nt.append(N2(1,1,t)*N2(tj,tk,u)*N2(t,u,w)*N2(ai,w,J)*N2(uj,uk,U)*N2(J,U,S))
    require(len(here)==len(there),'recoupling')
    if not here: return here,there,None
    V=np.array(V).T; W=np.array(W).T; w=weights((ai,tj,uj,1,tk,uk,1))[m]; require(max(np.abs(V).max(),np.abs(W).max())<2**30,'size'); P=multiply(V.T,w[:,None]*W); D=lcm(*nh); d=np.array([D//x for x in nh],object)
    require((multiply(P.T,d[:,None]*P)==np.diag(np.array(nt,object))*D).all(),'the two coupling schemes do not span the same space'); return here,there,P
def tree_basis(T,S): return [(x,y,z,J) for x in arm(T[0]) for y in arm(T[1]) for J in fuse(x[3],y[3]) for z in arm(T[2]) if S in fuse(J,z[3])]
def block(T,S,z):
    """2^44 (K' - k) is completed by the caller: returns the integer matrix of K', the norms close to 1, the bound on row sums of the rounding error"""
    b=tree_basis(T,S); n=len(b); index={x:i for i,x in enumerate(b)}; B=np.zeros((n,n),np.int64); error=0
    norm=[arm_norm(T[0],x)*arm_norm(T[1],y)*arm_norm(T[2],w)*N2(x[3],y[3],J)*N2(J,w[3],S) for x,y,w,J in b]; root=[isqrt(2**120//x) for x in norm]
    for i in range(3):
        j,k=[x for x in range(3) if x!=i]; size=0
        for tj,uj in sorted({x[:2] for x in side(T[j])}):
            for tk,uk in sorted({x[:2] for x in side(T[k])}):
                p=(max(tj,tk),min(tj,tk)); cols=[]; pos={}; data={}
                for y in arm(T[i]):
                    here,there,P=recoupling(i,y[3],tj,uj,tk,uk,S)
                    for (wa,wb,J) in here:
                        s=[(tj,uj)+wa,(tk,uk)+wb]; s.insert(i,y); pos[y,wa,wb,J]=len(cols); cols.append(index[s[0],s[1],s[2],J])
                    for r,(t,u,w,J,U) in enumerate(there):
                        A=p+((0,) if tj!=tk else (sign(t,u,tj,tk),)); f=-1 if tj<tk and t==0 else 1     # canonical order of the two sites of a side: larger pair spin first
                        data.setdefault((A,J,U),[]).append((y,(t,u,w),f,[pos[y,wa,wb,Q] for wa,wb,Q in here],P[:,r]))
                if not cols: continue
                G=lcm(*(N2(uj,uk,U)*N2(J,U,S) for _,J,U in data)); c=len(cols); size=max(size,c); left=[];right=[]; top=max(half_log(x) for A,J,U in data for x in star_norm(A,T[i],J))
                for (A,J,U),v in data.items():
                    st={x:q for q,x in enumerate(star_basis(A,T[i])[J])}; g=[half_log(x) for x in star_norm(A,T[i],J)]; Q=np.zeros((c,len(st)),object); require(len(v)==len(st),'states of the 13-site tree')
                    for y,x,f,rows,col in v: q=st[y,x]; Q[rows,q]=col*(f*arm_norm(T[i],y)<<(top-g[q]))
                    left.append(multiply(Q*(G//(N2(uj,uk,U)*N2(J,U,S))),z[A,T[i]][J])); right.append(Q)
                M=multiply(np.concatenate(left,1),np.concatenate(right,1).T); common=N2(1,1,tj)*N2(1,1,tk)*N2(T[j][0],T[j][1],uj)*N2(T[k][0],T[k][1],uk); s=np.array([root[q] for q in cols],object)
                M=((M*common*s[:,None]*s[None,:]<<FINE)//(G<<(ROUND+2*top+120))).astype(np.int64); require(np.abs(M).max()<2**54,'size of the block'); B[np.ix_(cols,cols)]+=M
        error+=size
    return B,[Fraction(x*r*r,2**120) for x,r in zip(norm,root)],error
def prove(stored,bits,target,only=None,verbose=True):
    t0=time.time(); ct=Counterterm(stored,bits); print('section 3: Y is exactly odd under the exchange of the two triangles of the central site, %.0f s'%(time.time()-t0),flush=True); z={}; loss=Fraction(0)
    for A in TYPES:
        for B in TYPES: z[A,B],l=rounded(ct,A,B); loss=max(loss,l)
    low=Fraction(3,2)*target+3*loss; states=0; count=0; big=0
    for T in itertools.combinations_with_replacement(TYPES,3):
        if only and T not in only: continue
        orders=len(set(itertools.permutations(T))); copies=2**sum(x==(2,0,0) for x in T); top=sum(max(y[3] for y in arm(x)) for x in T)
        for S in range(top%2,top+1,2):
            B,gram,error=block(T,S,z); n=len(B)
            if n==0: continue
            B[np.arange(n),np.arange(n)]+=np.array([(-low*g*2**FINE).__floor__() for g in gram]); require(prove_positive(B,error+1),'not proved positive: %s S=%d/2 dimension %d'%(T,S,n)); states+=n*(S+1)*orders*copies; count+=1; big=max(big,n)
        if verbose: print('  sides',T,'positive, %.0f s'%(time.time()-t0),flush=True)
    if not only: require(states==2**21,'the blocks do not add up to 2^21 states')
    print('sections 4, 5: %d blocks, largest %d, together %d states of 2^21 = %d, all positive; rounding of Z %.1e'%(count,big,states,2**21,float(loss))); return True
def main(folder,only=None):
    t0=time.time(); c=json.load(open(folder+'/certificate.json')); d=np.load(folder+'/coefficients.npz',allow_pickle=False); stored={k:d[k] for k in d.files}; target=Fraction(c['target'])
    print('check21.py',hashlib.sha256(open(os.path.abspath(__file__),'rb').read()).hexdigest(),'\ncoefficients',hashlib.sha256(open(folder+'/coefficients.npz','rb').read()).hexdigest(),'\nto be proved: E >= %s N for all networks without rings shorter than 6'%c['target']); check_geometry(); prove(stored,c['bits'],target,only)
    print('PROVED: E >= %s N   (%.0f s)'%(c['target'],time.time()-t0) if not only else 'partial run, nothing proved')
if __name__=='__main__':
    try:
        main(sys.argv[1])
    except Rejected as e: raise SystemExit('REJECTED: %s'%e)
