"""The counterterm of a solution, from the coupled basis of the optimizer to the product basis of check.py. Not part of the proof: check.py accepts any matrix as a guess.
coupled.py write solution.pkl target folder"""
import json, os, pickle, sys
from arms import *
class Basis:
    def __init__(s,n):
        """n labels, numbered in the order of the types of the optimizer"""
        V1=Arm({k:{1:1} for k in range(n)},{k:spin_root(1) for k in range(n)}); s.S1=Side(V1); s.V=with_site(s.S1.dim); s.S=Side(s.V); s.keys=[]
        for a,A in enumerate(s.S.types):
            for z,Z in enumerate(s.V.types):
                L={}
                for Jz in sorted(s.V.dim[Z]):
                    for wa in sorted(s.S.dim[A]):
                        for I in tri(Jz,wa): L.setdefault(I,[]).append((Jz,wa))
                s.keys+=[(a,z,I,L[I]) for I in sorted(L)]
    def arm(s,X,J): return np.stack([np.einsum('abw,wsj->sabj',cgt(1,1,w),cgt(w,1,J)).reshape(8,J+1) for w,_ in s.V.st[X][J]],1)          # places: site, pair
    def side(s,A,w):
        X,Y,_=A; U=[]
        for j1,a,j2,b in s.S.un[A][w]: U.append(np.einsum('xi,yj,ijk->xyk',s.arm(X,j1)[:,a],s.arm(Y,j2)[:,b],cgt(j1,j2,w)))
        return np.einsum('uxyk,um->xymk',np.array(U),s.S.sym[A][w])
def vectors(B,A,Z,I,L):
    out=[]
    for Jz,wa in L:
        a=B.arm(Z,Jz); b=B.side(A,wa); out.append(np.einsum('zmi,xynj,ijk->zxymnk',a,b,cgt(Jz,wa,I),optimize=True).reshape(512,-1,I+1))
    return np.concatenate(out,1)
def guess(lab,stored):
    from check import states, transport, arms_moved
    B=Basis(lab.n); T=B.S.types; Zs=B.V.types; by={}; cache={}
    for a,z,I,L in B.keys: by.setdefault((Zs[z][:2],T[a][0][:2],T[a][1][:2]),[]).append((T[a],Zs[z],I,L,'%d_%d_%d'%(a,z,I)))
    def shape(A,Z): return (Z[2],A[0][2],A[1][2],A[2])                  # the vectors depend on the exchange signs only
    def f(z,x,y,up):
        idx=511-states(9,up); R=np.zeros((len(idx),)*2)
        for A,Z,I,L,nm in by[z,x,y]:
            k=(I-(2*up-9))//2
            if k<0 or k>I: continue
            c=(shape(A,Z),I)
            if c not in cache: cache[c]=vectors(B,A,Z,I,L)
            v=cache[c][idx][:,:,k]; Y=stored[nm].astype(float)*2.**-30; Q=v@Y@v.T
            if x==y and A[0]!=A[1]: Q=Q+transport(Q,up,arms_moved((0,2,1),(0,0,0)))
            R+=Q
        return R/(2*(2 if x==y else 1)*2**sum(a==b for a,b in (z,x,y)))
    return f
def table(spec):
    """pair spins and rule of the labels of a level '1,exact' or '1,x,exact'"""
    q=spec.split(','); l=make(','.join(q[:-1])); R=l.R.types
    if q[0]=='0': return [0],[[[0,0],[0,0]]]*2
    if len(q)==2: return [0,1],[[[t]*2]*2 for t in (0,1)]
    f={}
    for X in l.L.data:
        for w,E in l.L.data[X].items():
            for z,*_ in E: assert f.setdefault((z[0],)+X[:2],z)==z
    return [z[0] for z in R],[[[R.index(f[(t,)+tuple(sorted((p,q)))]) for q in (0,1)] for p in (0,1)] for t in (0,1)]
def write(sol,target,folder):
    from cluster import Star
    D=pickle.load(open(sol,'rb')); spec=D.get('spec') or sol.split('/')[-1][2:-4]; st=Star(make(spec)); x=st.project(D['x'])*st.unit; pair,above=table(spec); B=Basis(len(pair)); out={}
    assert len(B.S.types)==len(st.S.types) and len(B.V.types)==len(st.V.types)
    for a,z,I,L in B.keys: k=(st.S.types[a],st.V.types[z],I); assert [(q[0],q[1]) for q in st.basis[k]]==L; out['%d_%d_%d'%(a,z,I)]=np.rint(st.mat(x,k)*2**30).astype(np.int32)
    os.makedirs(folder,exist_ok=True); np.savez_compressed(folder+'/coefficients.npz',**out); json.dump(dict(target=target,pair=pair,above=above),open(folder+'/certificate.json','w')); print('labels',pair,above,'lowest eigenvalue in the optimizer',D['e'])
if __name__=='__main__': write(*sys.argv[2:5])
