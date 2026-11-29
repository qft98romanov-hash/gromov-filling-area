"""Independent verification of 14,28,56 with widths zero, 5/2, and 2.

Run from the folder containing the certificate, geometric weights and C++ sources.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from bisect import bisect_right
from fractions import Fraction
import subprocess
import json
import ctypes
import numpy as np
from weights import key,geometric_weights

ROOT=Path(__file__).resolve().parent
def check():
    with TemporaryDirectory() as raw:
        tmp=Path(raw)
        enum=tmp/'enum'
        subprocess.run(['c++','-O3',ROOT/'enum_ticks.cpp','-o',enum],check=True)
        lib=tmp/'check.so'
        subprocess.run(['c++','-O3','-shared','-fPIC',ROOT/'fastcheck.cpp','-o',lib],check=True)
        validate=ctypes.CDLL(str(lib)).verify_hermitian
        ptr=ctypes.POINTER(ctypes.c_int64)
        validate.argtypes=[ctypes.c_int,ptr,ptr]
        parent=None
        for l,n in enumerate((14,28,56)):
            doc=json.loads((ROOT/f'width-level{l}.json').read_text())
            g=doc['grid'];width=doc['band_ticks'];T=doc['T']
            assert n==doc['n'] and width==(0,20,16)[l] and T>0 and type(T)==int
            assert g==sorted(set(g))==[-k for k in g[::-1]] and g[-1]==4*n and all(type(k)==int for k in g)
            assert width-4*n in g
            fil=np.load(ROOT/f'width-level{l}.npz');p=fil['p'];rows=fil['rows']
            assert p.dtype==np.int64 and rows.dtype==np.int64
            # These conservative bounds keep doubling, NumPy's row sums,
            # and the 128-bit arithmetic of the rounded Schur test in range.
            assert np.all(abs(p)<2**52) and np.all(rows>0) and np.all(rows<2**52) and np.all(rows.sum(1)<=T)
            weights,_=geometric_weights(n,g); keys=sorted(weights); ids={k:i for i,k in enumerate(keys)}
            assert len(p)==len(keys)
            if parent:
                pg,pm,pp,pT=parent
                assert pT==T and set(2*v for v in pg)<=set(g)
                scale=[4*v for v in pg]
                for index,(k,u,v) in enumerate(keys):
                    if min(g[u],g[v])<width-4*n or max(g[u+1],g[v+1])>4*n-width:
                        continue
                    if k%2==0:
                        a=bisect_right(scale,g[u]+g[u+1])-1
                        b=bisect_right(scale,g[v]+g[v+1])-1
                        assert 2*p[index]==pp[pm[key(n//2,k//2,a,b,len(pg)-1)]]
                    else:
                        assert p[index]==0
            parent=(g,ids,p,T)
            name=tmp/f'labels{n}'
            subprocess.run([enum,str(n),str(width),name,*map(str,g)],check=True,stderr=subprocess.DEVNULL)
            labels=np.fromfile(name,dtype=np.uint8).reshape(-1,n);assert rows.shape==labels.shape
            m=len(g)-1;lut=np.zeros((n,m,m),np.int16)
            for k in range(1,n):
                for u in range(m):
                    for v in range(m):
                        lut[k,u,v]=ids.get(key(n,k,u,v,m),-1)
            i,j=np.triu_indices(n,1)
            for start in range(0,len(labels),256):
                L=labels[start:start+256];rr=lut[j-i,L[:,i],L[:,j]];assert np.all(rr>=0)
                edges=np.ascontiguousarray(p[rr]);dd=np.ascontiguousarray(2*rows[start:start+len(L)])
                for e,d in zip(edges,dd):
                    assert validate(n,e.ctypes.data_as(ptr),d.ctypes.data_as(ptr))
            rho=Fraction(sum(weights[k]*int(w) for k,w in zip(keys,p)),128*n*n*T)
            assert str(rho)==doc['rho'];print(n,len(rows),rho,flush=True)
        print('verified',rho,'times pi squared')

if __name__=='__main__':
    check()
