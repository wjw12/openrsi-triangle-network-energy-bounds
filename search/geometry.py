"""Kagome lattice: sites = integer pairs (u,v) not both even; nearest neighbours differ by +-(1,0), +-(0,1), +-(1,-1)."""
import itertools, collections
NN=[(1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)]
def site(p): return p[0]%2 or p[1]%2
def nbrs(p): return [q for q in ((p[0]+a,p[1]+b) for a,b in NN) if site(q)]
def triangles(p):
    n=nbrs(p); return [frozenset((p,a,b)) for a,b in itertools.combinations(n,2) if b in nbrs(a)]
def other(t,p): return [x for x in triangles(p) if x!=t][0]
def tree(start,depth):
    """triangles reached from the triangles in start, with repetition kept so that coincidences are visible"""
    T=list(start); level=[(t,p) for t in start for p in t if sum(p in s for s in start)==1]; sites=[p for p in set().union(*start)]
    for _ in range(depth):
        new=[]
        for t,p in level:
            o=other(t,p); T.append(o); q=[x for x in o if x!=p]; sites+=q; new+=[(o,x) for x in q]
        level=new
    return T,sites
if __name__=='__main__':
    p=(1,0); A,B=triangles(p); assert len(nbrs(p))==4
    for name,start,d in (('site-centred',[A,B],1),('triangle-centred',[A],1),('triangle-centred',[A],2),('site-centred',[A,B],2),('triangle-centred',[A],3)):
        T,s=tree(start,d); bonds=sum(b in nbrs(a) for a,b in itertools.combinations(set(s),2))
        print(name,'depth',d,'triangles',len(set(T)),'of',len(T),'sites',len(set(s)),'of',len(s),'distinct' if len(set(s))==len(s) else 'NOT distinct','| bonds inside triangles',3*len(set(T)),'all induced bonds',bonds)
