from time import perf_counter
from scipy import sparse
from pathlib import Path
import numpy as np, ctypes
p=Path(__file__).parent
rng=np.random.default_rng(1);m,n=6000,684
q=np.zeros((m,n));gp=rng.choice(n,(200,82),replace=True)
for i in range(m):
 idx=gp[i%200];q[i,idx]=rng.standard_normal(len(idx))
a=sparse.csr_matrix(q);at=a.T.tocsr();y=rng.random(m);ptr=lambda s:s.ctypes.data_as(ctypes.c_void_p);B=np.zeros((n,n));lib=ctypes.CDLL(str(p.resolve()/'normal.so')).normal
lib.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*5;arr=[ptr(x) for x in (a.indptr,a.indices,a.data,y,B)];t=perf_counter()
for i in range(5):lib(n,m,*arr)
elapsed=perf_counter()-t;t=perf_counter()
for i in range(5):C=(at@a.multiply(y[:,None])).toarray()
print(elapsed,(perf_counter()-t),np.max(abs(C-B)))
