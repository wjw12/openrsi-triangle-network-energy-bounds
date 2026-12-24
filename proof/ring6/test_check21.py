"""Controls for check21.py: false statements must be rejected."""
import check21 as C, json, numpy as np, sys
from fractions import Fraction
f=sys.argv[1]; c=json.load(open(f+'/certificate.json')); d=np.load(f+'/coefficients.npz'); st={k:d[k] for k in d.files}; T=C.TYPES
def rejected(run,what):
    try: run()
    except C.Rejected as e: print('rejected as it must be:',what,'|',e,flush=True); return
    raise SystemExit('NOT REJECTED: '+what)
C.check_geometry()
for t in ('-0.45095','-0.4508'): rejected(lambda:C.prove(st,c['bits'],Fraction(t),[(T[2],)*3],False),'target '+t)
bad=dict(st); k='22_5'; bad[k]=bad[k].copy(); bad[k][0,0]+=2**34; rejected(lambda:C.prove(bad,c['bits'],Fraction(c['target']),[(T[2],)*3],False),'one coefficient changed by 2^-6 (the counterterm stays valid, the bound gets worse)')
bad=dict(st); bad[k]=bad[k].copy(); bad[k][0,1]+=1; rejected(lambda:C.Counterterm(bad,c['bits']),'non-symmetric coefficients')
ex=C.exchange; C.exchange=lambda A,B,J:ex(A,B,J)*(1 if A!=B else 2); rejected(lambda:C.Counterterm(st,c['bits']),'wrong exchange matrices: Y no longer odd'); C.exchange=ex
w=C.other; C.other=lambda t,p:w(t,p) if p!=(1,1) else t; rejected(C.check_geometry,'wrong lattice')
C.other=w; C.prove(st,c['bits'],Fraction('-0.4511'),[(T[2],)*3],False); print('a true statement in the same sector passes')
