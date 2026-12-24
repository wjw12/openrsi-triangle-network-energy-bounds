"""Recoupling coefficients. All spins are written as twice their value."""
from functools import lru_cache
from math import factorial as F, sqrt
import numpy as np
def tri(a,b): return range(abs(a-b),a+b+1,2)
def ok(a,b,c): return abs(a-b)<=c<=a+b and (a+b+c)%2==0
def ph(n): assert n%2==0; return -1. if (n//2)%2 else 1.
def delta(a,b,c): return F((a+b-c)//2)*F((a-b+c)//2)*F((-a+b+c)//2)/F((a+b+c)//2+1)
@lru_cache(None)
def sixj(a,b,c,d,e,f):
    if not(ok(a,b,c) and ok(a,e,f) and ok(d,b,f) and ok(d,e,c)): return 0.
    p=sqrt(delta(a,b,c)*delta(a,e,f)*delta(d,b,f)*delta(d,e,c)); s=0; lo=[a+b+c,a+e+f,d+b+f,d+e+c]; hi=[a+b+d+e,b+c+e+f,c+a+f+d]
    for t in range(max(lo)//2,min(hi)//2+1):
        q=1
        for x in lo: q*=F(t-x//2)
        for x in hi: q*=F(x//2-t)
        s+=(-1)**t*F(t+1)/q
    return p*s
@lru_cache(None)
def assoc(a,b,c,ab,bc,J):
    """<((a b)ab c)J|(a (b c)bc)J>"""
    return ph(a+b+c+J)*sqrt((ab+1)*(bc+1))*sixj(a,b,ab,c,J,bc) if ok(a,b,ab) and ok(b,c,bc) and ok(ab,c,J) and ok(a,bc,J) else 0.
@lru_cache(None)
def swap(a,b,c,ab,ac,J):
    """<((a b)ab c)J|((a c)ac b)J>"""
    if not(ok(a,b,ab) and ok(ab,c,J) and ok(a,c,ac) and ok(ac,b,J)): return 0.
    return sum(assoc(a,b,c,ab,x,J)*ph(b+c-x)*assoc(a,c,b,ac,x,J) for x in tri(b,c))
@lru_cache(None)
def nine(a,b,c,d,ab,cd,ac,bd,J):
    """<((a b)ab (c d)cd)J|((a c)ac (b d)bd)J>"""
    s=0.
    for x in tri(ab,c):                       # ((ab c)x d)J -> (((a c)ac b)x d)J -> (ac (b d)bd)J
        if ok(x,d,J): s+=assoc(ab,c,d,x,cd,J)*swap(a,b,c,ab,ac,x)*assoc(ac,b,d,x,bd,J)
    return s
@lru_cache(None)
def cg(a,ma,b,mb,c):
    m=ma+mb
    if abs(m)>c or c<abs(a-b) or c>a+b: return 0.
    f=lambda x: F(x//2)
    pre=sqrt((c+1)*f(c+a-b)*f(c-a+b)*f(a+b-c)/f(a+b+c+2))*sqrt(f(c+m)*f(c-m)*f(a-ma)*f(a+ma)*f(b-mb)*f(b+mb)); s=0
    for k in range(0,a+b+c+2,2):
        d=[k,a+b-c-k,a-ma-k,b+mb-k,c-b+ma+k,c-a-mb+k]
        if min(d)>=0: s+=(-1)**(k//2)/np.prod([float(f(x)) for x in d])
    return pre*s
@lru_cache(None)
def cgt(a,b,c): return np.array([[[cg(a,a-2*i,b,b-2*j,c) if a-2*i+b-2*j==c-2*k else 0. for k in range(c+1)] for j in range(b+1)] for i in range(a+1)])
