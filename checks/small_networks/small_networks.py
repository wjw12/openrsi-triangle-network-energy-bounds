"""Exact energies per spin of connected graphs with three neighbours and few vertices (Lanczos, S^z = 0 or 1/2), lowest and highest value for every shortest ring.
small_networks.py vertices smallest_ring [part/parts]"""
import sys, numpy as np, networkx as nx
from scipy.sparse.linalg import LinearOperator, eigsh
KNOWN={(4,3):1,(6,3):2,(8,3):5,(10,3):19,(12,3):85,(14,3):509,(10,5):1,(12,5):2,(14,5):9,(16,5):49,(14,6):1,(16,6):1}     # number of connected cubic graphs, OEIS A002851, A014372, A014374
def energy(g):
    E=list(g.edges()); n=len(E); B=[(i,j) for i in range(n) for j in range(i) if set(E[i])&set(E[j])]; s=np.arange(2**n,dtype=np.int32); c=np.zeros(2**n,np.int8)
    for i in range(n): c+=((s>>i)&1).astype(np.int8)
    s=s[c==n//2]; T=[np.searchsorted(s,s^((((s>>i)^(s>>j))&1)*((1<<i)|(1<<j)))).astype(np.int32) for i,j in B]
    def f(x):
        y=-len(B)/4*x
        for t in T: y+=x[t]/2
        return y
    return eigsh(LinearOperator((len(s),)*2,matvec=f,dtype=float),k=1,which='SA',tol=1e-6)[0][0]/n
def cubic(n,ring):
    """connected graphs with n vertices and no ring shorter than `ring`, from a random walk that exchanges the ends of two edges"""
    out=[nx.complete_graph(4)] if n==4 else []; seen={}; rng=np.random.default_rng(0); g=nx.random_regular_graph(3,n,seed=1); steps=0; score=lambda g:sum(3**(ring-len(c)) for c in nx.simple_cycles(g,length_bound=ring-1)) if ring>3 else 0; s=score(g)
    while len(out)<KNOWN[n,ring] and steps<400000:
        steps+=1; E=list(g.edges()); i,j=rng.choice(len(E),2,replace=False); (a,b),(c,d)=E[i],E[j]
        if rng.random()<.5: c,d=d,c
        if len({a,b,c,d})<4 or g.has_edge(a,c) or g.has_edge(b,d): continue
        h=g.copy(); h.remove_edges_from([(a,b),(c,d)]); h.add_edges_from([(a,c),(b,d)]); t=score(h)
        if rng.random()>np.exp((s-t)/3): continue
        g,s=h,t
        if s or not nx.is_connected(g): continue
        k=str(sorted(np.round(np.linalg.eigvalsh(nx.to_numpy_array(g)),6)+0.))
        if any(nx.is_isomorphic(g,q) for q in seen.get(k,[])): continue
        seen.setdefault(k,[]).append(g); out.append(g)
    return out
n,ring=int(sys.argv[1]),int(sys.argv[2]); L=cubic(n,ring); r={}; print('%d triangles, %d spins, no ring shorter than %d: %d of %d connected networks found'%(n,3*n//2,ring,len(L),KNOWN[n,ring]),flush=True)
k,m=map(int,(sys.argv[3] if len(sys.argv)>3 else '0/1').split('/'))
for g in L[k::m]:
    r.setdefault(nx.girth(g),[]).append(energy(g))
    if m>1: print('   network with shortest ring %d: %.6f'%(nx.girth(g),r[nx.girth(g)][-1]),flush=True)
for k in sorted(r): print('   shortest ring %d: %d networks, energy per spin from %.6f to %.6f'%(k,len(r[k]),min(r[k]),max(r[k])),flush=True)
