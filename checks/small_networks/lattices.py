"""Hyperkagome lattice from coordinates: its network of triangles, shortest ring, sizes of the trees. Counting lemma of THEOREM.md on many graphs."""
import itertools, networkx as nx, numpy as np
def srs(L):
    """network of triangles: 8 vertices per cubic cell (positions x of the space group I4_132, site 8a), neighbours at distance sqrt(2)/4; the sites are the bond centres. Unit: 1/8 of the cell"""
    base=[(1,1,1),(3,7,5),(5,3,7),(7,5,3)]; base+=[tuple((x+4)%8 for x in b) for b in base]; n=8*L; V=[tuple(b[i]+8*c[i] for i in range(3)) for c in itertools.product(range(L),repeat=3) for b in base]; g=nx.Graph(); g.add_nodes_from(V)
    S=set(V); steps=[d for d in itertools.product(range(-2,3),repeat=3) if sum(x*x for x in d)==8]
    for a in V:
        for d in steps:
            b=tuple((x+y)%n for x,y in zip(a,d))
            if b in S: g.add_edge(a,b)
    return g
def tree(g,roots,k):
    """edges with an end at distance at most k from the roots"""
    d={r:0 for r in roots}; q=list(roots)
    for x in q:
        if d[x]<k:
            for y in g[x]:
                if y not in d: d[y]=d[x]+1; q.append(y)
    return {frozenset(e) for x in d for e in g.edges(x)}
def lemma(g):
    r=nx.girth(g)
    for k in (1,2,3):
        assert all(len(tree(g,[v],k))==3*(2**(k+1)-1) for v in g)==(r>=2*k+2); assert all(len(tree(g,e,k))==2**(k+3)-3 for e in g.edges())==(r>=2*k+3)
    return r
if __name__=='__main__':
    for L in (2,3,4):
        g=srs(L); assert all(d==3 for _,d in g.degree()); print('hyperkagome, %d cubic cells: %d sites, %d triangles, connected %s, shortest ring %d'%(L**3,g.number_of_edges(),len(g),nx.is_connected(g),nx.girth(g)))
    S={v:[len(tree(g,[v],k)) for k in (1,2,3,4)] for v in g}; T=[[len(tree(g,e,k)) for k in (1,2,3)] for e in g.edges()]; print('trees of a triangle',set(map(tuple,S.values())),'trees of a site',set(map(tuple,T)))
    count={}
    rng=np.random.default_rng(0)
    for i in range(400):
        n=int(rng.choice([10,14,20,30,40,60])); g=nx.random_regular_graph(3,n,seed=i); r=lemma(g); count[r]=count.get(r,0)+1
    for nm,g in (('Petersen',nx.petersen_graph()),('Heawood',nx.heawood_graph()),('McGee',nx.LCF_graph(24,[12,7,-7],8)),('Tutte-Coxeter',nx.LCF_graph(30,[-13,-9,7,-7,9,13],5)),('Tutte 12-cage',nx.LCF_graph(126,[17,27,-13,-59,-35,35,-11,13,-53,53,-27,21,57,11,-21,-57,59,-17],7))): print(nm,'triangles',len(g),'shortest ring',lemma(g))
    print('lemma tested on 400 random graphs, shortest rings',dict(sorted(count.items())))
