"""Identity sum_v K_v = H on graphs (three neighbours per vertex), with random orders of neighbours.
(a) per edge i=(v,w): Y(i; v, w) + Y(i; w, v) = 0 as operators on the 13 spins, tested on random complex vectors;
(b) <phi| sum_v K_v - H |psi> for random complex product states on the whole graph."""
import sys, itertools, random, warnings, numpy as np, own, graphs
warnings.filterwarnings('ignore')
from own import cg, Y
CL=list(itertools.product((0,2),repeat=2)); Wp={p:np.einsum('abp,cdq->abcdpq',cg(1,1,p[0]),cg(1,1,p[1])).reshape(16,-1) for p in CL}
def project(vec):
    """13 legs (s1 s2 r r r r)_B e (s1 s2 r r r r)_A -> {(PB,PA): vector with the pairs as spins}"""
    T=vec.reshape(4,16,2,4,16); return {(b,a):np.einsum('xiezj,ip,jq->xpezq',T,Wp[b],Wp[a]).ravel() for b in CL for a in CL}
def embed(parts):
    out=0
    for (b,a),v in parts.items(): out=out+np.einsum('xpezq,ip,jq->xiezj',v.reshape(4,Wp[b].shape[1],2,4,Wp[a].shape[1]),Wp[b],Wp[a])
    return out.ravel()
def apply_Y(vec): return embed({k:Y(*k)@v for k,v in project(vec).items()})
def element(bra,ket):
    a=project(bra); b=project(ket); return sum(a[k].conj()@(Y(*k)@b[k]) for k in a)
def legs(A,eid,v,w):
    """13 edges for Y(i; v, w): v is side A, w is side B"""
    def sd(x,y):
        o=[z for z in A[x] if z!=y]; return [eid[x,o[0]],eid[x,o[1]]]+[eid[o[0],z] for z in A[o[0]] if z!=x]+[eid[o[1],z] for z in A[o[1]] if z!=x]
    return sd(w,v)+[eid[v,w]]+sd(v,w)
def kron(vs):
    r=np.ones(1,complex)
    for v in vs: r=np.kron(r,v)
    return r
S=[np.array([[0,1],[1,0]])/2,np.array([[0,-1j],[1j,0]])/2,np.array([[1,0],[0,-1]])/2]
def run(name,E,seed):
    rnd=random.Random(seed); rng=np.random.default_rng(seed); A=graphs.adjacency(E)
    for x in A: rnd.shuffle(A[x])
    eid={}
    for n,(a,b) in enumerate(E): eid[a,b]=eid[b,a]=n
    N=len(E); d13=d21=True
    for v in A:
        s=[eid[v,w] for w in A[v]]
        for w in A[v]:
            d13&=len(set(legs(A,eid,v,w)))==13; s+=[eid[w,u] for u in A[w] if u!=v]
            for u in A[w]:
                if u!=v: s+=[eid[u,x] for x in A[u] if x!=w]
        d21&=len(set(s))==21
    worst=0; size=0
    if d13:
        for v,w in E:
            L1=legs(A,eid,v,w); L2=legs(A,eid,w,v); order=sorted(L1); assert sorted(L2)==order; psi=rng.normal(size=2**13)+1j*rng.normal(size=2**13); psi/=np.linalg.norm(psi); T=psi.reshape((2,)*13); out=[]
            for L in (L1,L2):
                p=[order.index(x) for x in L]; out.append(apply_Y(T.transpose(p).ravel()).reshape((2,)*13).transpose(np.argsort(p)).ravel())
            worst=max(worst,np.linalg.norm(out[0]+out[1])); size=max(size,np.linalg.norm(out[0]))
    # product states
    phi=rng.normal(size=(N,2))+1j*rng.normal(size=(N,2)); psi=rng.normal(size=(N,2))+1j*rng.normal(size=(N,2)); ov=np.array([phi[i].conj()@psi[i] for i in range(N)]); tot=np.prod(ov)
    ss=lambda i,j:sum((phi[i].conj()@s@psi[i])*(phi[j].conj()@s@psi[j]) for s in S)*tot/(ov[i]*ov[j])
    hv={v:sum(ss(eid[v,a],eid[v,b]) for a,b in itertools.combinations(A[v],2)) for v in A}; H=sum(hv.values()); K=0; Yabs=0
    for v in A:
        K+=hv[v]/2
        for w in A[v]:
            L=legs(A,eid,v,w); K+=hv[w]/6
            if d13: y=element(kron([phi[i] for i in L]),kron([psi[i] for i in L]))*tot/np.prod(ov[L]); K+=y; Yabs+=abs(y)
    print(f'{name}: {len(A)} vertices, {N} spins, shortest ring {graphs.girth(E)}, bipartite {graphs.bipartite(E)}, 13 distinct sites {d13}, 21 distinct sites {d21}; '
          f'(a) largest |[Y(i;v,w)+Y(i;w,v)] psi| = {worst:.1e} (|Y psi| up to {size:.2f}); (b) |<phi|sum K_v - H|psi>| = {abs(K-H):.1e}, |<phi|H|psi>| = {abs(H):.2f}, sum of |Y terms| = {Yabs:.2f}',flush=True)
if __name__=='__main__':
    G=[('Coxeter',graphs.coxeter()),('McGee',graphs.MCGEE),('Heawood',graphs.lcf(14,[5,-5])),('Moebius-Kantor',graphs.lcf(16,[5,-5])),('random 18, odd rings',graphs.random_cubic(18,6,18,True)),('random 24, odd rings',graphs.random_cubic(24,6,24,True)),
       ('random 40',graphs.random_cubic(40,6,40)),('Petersen',[(i,(i+1)%5) for i in range(5)]+[(i,i+5) for i in range(5)]+[(5+i,5+(i+2)%5) for i in range(5)]),('cube',[(a,a^(1<<k)) for a in range(8) for k in range(3) if a<a^(1<<k)])]
    for n,(name,E) in enumerate(G): run(name,E,n)
