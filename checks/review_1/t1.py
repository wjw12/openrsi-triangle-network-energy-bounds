import numpy as np, itertools, own
from own import *
# CG tensors orthonormal
for a,b in [(1,1),(2,2),(2,1),(3,2),(4,3),(2,0)]:
    M=np.concatenate([cg(a,b,c).reshape(-1,c+1) for c in fuse(a,b)],1); assert np.allclose(M.T@M,np.eye(M.shape[1])) and M.shape[0]==M.shape[1]
print('cg ok')
worst=0
for PB in itertools.product((0,2),repeat=2):
    for PA in itertools.product((0,2),repeat=2):
        y=Y(PB,PA); dB=4*(PB[0]+1)*(PB[1]+1); dA=4*(PA[0]+1)*(PA[1]+1)
        assert np.allclose(y,y.T)
        # odd under exchange of the sides
        ys=Y(PA,PB).reshape(dA,2,dB,dA,2,dB).transpose(2,1,0,5,4,3).reshape(y.shape); a=np.abs(y+ys).max()
        # exchange of the two sites of side A with their pairs
        PAs=PA[::-1]; t=Y(PB,PAs).reshape(dB*2,2,2,PAs[0]+1,PAs[1]+1,dB*2,2,2,PAs[0]+1,PAs[1]+1).transpose(0,2,1,4,3,5,7,6,9,8).reshape(y.shape); b=np.abs(y-t).max()
        PBs=PB[::-1]; t=Y(PBs,PA).reshape(2,2,PBs[0]+1,PBs[1]+1,2*dA,2,2,PBs[0]+1,PBs[1]+1,2*dA).transpose(1,0,3,2,4,6,5,8,7,9).reshape(y.shape); c=np.abs(y-t).max()
        print(PB,PA,'dim',len(y),'|Y|max %.3f'%np.abs(y).max(),'odd %.1e swapA %.1e swapB %.1e'%(a,b,c),'trace %.1e'%np.trace(y)); worst=max(worst,a,b,c)
print('worst',worst)
