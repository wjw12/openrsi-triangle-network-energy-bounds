"""The identity sum_v K_v = H of PROOF.md uses only that every site lies in exactly two triangles, every bond in one, and that the 21 sites of each tree are distinct.
Test of these conditions for the hyperkagome lattice (sites = midpoints of the bonds of the chiral cubic graph with rings of ten), from coordinates."""
import itertools, collections
from fractions import Fraction as F
# hyperkagome as the pyrochlore lattice with one of four sites of every tetrahedron removed: built here from the 8 vertices per cubic cell of the graph (10,3)-a
V=[(1,1,1),(3,7,5),(7,5,3),(5,3,7),(5,5,5),(7,3,1),(3,1,7),(1,7,3)]     # Wyckoff 8a of P4_332 / I4_132, units a/8
def check(L):
    n=8*L; P=[tuple(8*c+x for c,x in zip(o,v)) for o in itertools.product(range(L),repeat=3) for v in V]
    d2=lambda p,q:sum(min((a-b)%n,(b-a)%n)**2 for a,b in zip(p,q)); m=min(d2(P[0],q) for q in P[1:]); nb={p:[q for q in P if q!=p and d2(p,q)==m] for p in P}
    assert all(len(x)==3 for x in nb.values()),collections.Counter(len(x) for x in nb.values())
    girth=99
    p=P[0]; dist={p:0}; par={p:None}; todo=collections.deque([p])
    while todo:
        a=todo.popleft()
        for b in nb[a]:
            if b not in dist: dist[b]=dist[a]+1; par[b]=a; todo.append(b)
            elif par[a]!=b: girth=min(girth,dist[a]+dist[b]+1)
    site=lambda a,b:frozenset((a,b)); tri={a:[site(a,b) for b in nb[a]] for a in P}; count=collections.Counter(s for t in tri.values() for s in t); assert set(count.values())=={2}
    pairs=[frozenset(x) for t in tri.values() for x in itertools.combinations(t,2)]; assert len(set(pairs))==len(pairs)
    for v in P:
        s=list(tri[v])
        for w in nb[v]:
            s+=[x for x in tri[w] if x!=site(v,w)]
            for u in nb[w]:
                if u!=v: s+=[x for x in tri[u] if x!=site(w,u)]
        assert len(s)==len(set(s))==21
    print('box of',L,'cubic cells per side:',len(count),'sites,',len(P),'triangles, shortest ring of triangles',girth,'; every site in two triangles, every bond in one triangle, 21 distinct sites in every tree')
for L in (2,3): check(L)
