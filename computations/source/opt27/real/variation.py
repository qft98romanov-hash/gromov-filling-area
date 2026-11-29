"""Shape derivative for an arbitrary cyclic-equivariant Lipschitz boundary loop at the distance loop."""
from pathlib import Path
import sys,numpy as np
p=Path(__file__).resolve().parents[1]/'release';sys.path.insert(0,str(p))
from verify_branch import get_boundary
base,edges=get_boundary(sys.argv[1]);n=base['n'];W=np.zeros((n,n));j,k=np.triu_indices(n,1);W[j,k]=np.asarray(edges)/base['T'];W-=W.T.copy();sig=np.ones(n);sig[0]=-1;g=W@sig
# Differentiate along u=u0+v even and antiperiodic, with v nondecreasing on half-circle, in units h.
# Pair i=0 and i=1 sample v near 0, i=2 samples [1,2], ... i=n-1 samples [n-2,n-1]; missing [n-1,n], restored by antiperiodicity.
a=np.zeros(n);a[0]=g[0];a[:n-1]+=g[1:];g2=a[:n//2]-a[:n//2-1:-1]
print('Sum of row support / unit, signed first variations for alterations of cyclic boundary loop',flush=True)
print('g2',np.round(g2,5));print('thresholds',np.round(-np.cumsum(g2)*2*np.pi**2/n,6));print('norm component',np.linalg.norm(g))
