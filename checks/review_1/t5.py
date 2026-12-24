"""Exact lowest energies of small networks: spins on the edges of a graph, S.S between edges that share a vertex. Own Lanczos in the sector of smallest |S^z|."""
import sys, time, itertools, warnings, numpy as np, graphs
warnings.filterwarnings('ignore')
from scipy.sparse.linalg import LinearOperator, eigsh
def energy(E):
    n=len(E); B=[(i,j) for i in range(n) for j in range(i) if set(E[i])&set(E[j])]
    s=np.array([sum(1<<i for i in c) for c in itertools.combinations(range(n),n//2)],dtype=np.int64) if n<=16 else None
    if s is None:
        a=np.arange(2**n,dtype=np.int32); c=np.zeros(2**n,np.int8)
        for i in range(n): c+=((a>>i)&1).astype(np.int8)
        s=a[c==n//2]; del a,c
    s=np.sort(s); T=[]
    for i,j in B: d=((s>>i)^(s>>j))&1; T.append(np.searchsorted(s,s^(d*((1<<i)|(1<<j)))).astype(np.int32))
    f=lambda x: sum(x[t] for t in T)/2-len(B)/4*x
    if len(s)<3000: M=np.array([f(e) for e in np.eye(len(s))]); return np.linalg.eigvalsh(M)[0],n,len(B)
    return eigsh(LinearOperator((len(s),)*2,matvec=f,dtype=float),k=1,which='SA',tol=1e-10)[0][0],n,len(B)
def report(name,E):
    t=time.time(); A=graphs.adjacency(E); deg=sorted(len(x) for x in A.values()); e,n,b=energy(E); g=graphs.girth(E)
    print(f'{name}: {n} spins, {b} bonds, vertices with 3/2/1 neighbours {deg.count(3)}/{deg.count(2)}/{deg.count(1)}, shortest ring {g if g<99 else "none"}, energy {e:.6f}, per spin {e/n:.6f}, '
          f'-0.45101 N {"obeyed" if e/n>=-0.45101 else "VIOLATED"}  {time.time()-t:.0f}s',flush=True)
def tree(depth):
    """ball around a vertex of the tree with three neighbours per vertex; the last shell consists of vertices with one neighbour"""
    E=[]; front=[(0,None)]; n=1
    for d in range(depth):
        new=[]
        for v,p in front:
            for _ in range(3 if p is None else 2): E.append((v,n)); new.append((n,v)); n+=1
        front=new
    return E
def edge_tree():
    """13-site tree: two neighbouring vertices, their neighbours, and the next shell as leaves"""
    E=[(0,1)]; n=2
    for v in (0,1):
        for _ in range(2):
            a=n; E.append((v,a)); n+=1
            for _ in range(2): E.append((a,n)); n+=1
    return E
HEA=graphs.lcf(14,[5,-5]); MK=graphs.lcf(16,[5,-5])
def cut_vertex(E,vs):
    """open network: the three edges of each listed vertex stay but no longer meet (the vertex is replaced by three vertices with one neighbour)"""
    out=[]; n=1000
    for a,b in E:
        if a in vs: a=n; n+=1
        if b in vs: b=n; n+=1
        out.append((a,b))
    return out
SETS={'closed':[('Heawood',HEA),('Moebius-Kantor',MK)],
 'open':[('13-site tree',edge_tree()),('21-site tree',tree(3)),('ring of 6 vertices with 6 outer spins',[(i,(i+1)%6) for i in range(6)]+[(i,6+i) for i in range(6)]),
         ('ring of 10 vertices with 10 outer spins',[(i,(i+1)%10) for i in range(10)]+[(i,10+i) for i in range(10)]),
         ('Heawood, one vertex cut open',cut_vertex(HEA,{0})),('Heawood, vertices 0 and 7 cut open',cut_vertex(HEA,{0,7})),('Heawood, vertices 0 and 1 cut open',cut_vertex(HEA,{0,1}))],
 'missing':[('Heawood without 1 spin',HEA[1:]),('Heawood without 2 spins',HEA[2:]),('Heawood without 3 spins (far apart)',[e for k,e in enumerate(HEA) if k not in (0,7,14)]),
            ('Heawood without 7 spins (a perfect matching: one ring of 14 bonds)',[(i,(i+1)%14) for i in range(14)])]+[('ring of %d vertices with two neighbours'%n,[(i,(i+1)%n) for i in range(n)]) for n in (6,8,10,12,14,16)],
 'mk':[('Moebius-Kantor without 1 spin',MK[1:]),('Moebius-Kantor, one vertex cut open',cut_vertex(MK,{0}))],
 'short':[('K4, ring 3',[(i,j) for i in range(4) for j in range(i)]),('K(3,3), ring 4',[(i,3+j) for i in range(3) for j in range(3)]),('cube, ring 4',[(a,a^(1<<k)) for a in range(8) for k in range(3) if a<a^(1<<k)]),
          ('Petersen, ring 5',[(i,(i+1)%5) for i in range(5)]+[(i,i+5) for i in range(5)]+[(5+i,5+(i+2)%5) for i in range(5)])]}
if __name__=='__main__':
    for name,E in SETS[sys.argv[1]]: report(name,E)
