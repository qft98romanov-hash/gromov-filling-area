"""A second exact check of the base matrices. Requires NumPy and a C++17 compiler."""
from pathlib import Path
from ctypes import CDLL,c_int,c_void_p
from tempfile import TemporaryDirectory
import subprocess,sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'oriented'))
from geom import profiles

def run(spec_path,lib):
    spec=json.loads(spec_path.read_text()); n=spec['n']; diag=np.array(spec['d'],dtype=np.int64)*2
    weights=np.array(spec['p'],dtype=np.int64); assert all(abs(int(v)) < (1<<60) for v in weights)
    if 'parent' in spec:run(spec_path.parent/spec['parent'],lib)
    pats=profiles(n,spec['grid'],spec.get('band'))[2];assert len(pats)==len(diag)
    j,k=np.triu_indices(n,1);indices=np.arange(n)
    for first in range(0,len(pats),150):
        ds=np.ascontiguousarray(diag[first:first+150]); edges=np.ascontiguousarray(weights[np.array(pats[first:first+150])]);
        power=int(ds.max()).bit_length();unit=1<<power;bits=46
        H=np.zeros((len(ds),n,n),dtype='complex128');H[:,j,k]=1j*edges/unit;H+=H.conj().swapaxes(1,2);H[:,indices,indices]=ds/unit
        eigen=np.linalg.eigvalsh(H)[:,0];L=np.linalg.cholesky(H-(.6*eigen[:,None,None])*np.eye(n))
        X=np.ascontiguousarray(np.rint(L.real*(1<<bits)).astype(np.int64));Y=np.ascontiguousarray(np.rint(L.imag*(1<<bits)).astype(np.int64));
        assert np.all(X[:,j,k]==0) and np.all(Y[:,j,k]==0)
        for z in range(len(ds)):
            assert lib(n,2*bits-power,edges[z].ctypes.data,ds[z].ctypes.data,X[z].ctypes.data,Y[z].ctypes.data), (n,first+z)
    print(n,len(pats),'exact Gram residuals passed',flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O.')
    with TemporaryDirectory() as tmp:
        so=Path(tmp)/'gram.so';subprocess.run(['c++','-O3','-fPIC','-shared','-std=c++17',str(HERE/'gram_exact.cpp'),'-o',str(so)],check=True)
        b=CDLL(str(so));fun=b.check;fun.argtypes=[c_int,c_int,c_void_p,c_void_p,c_void_p,c_void_p];fun.restype=c_int
        run(Path(sys.argv[1] if len(sys.argv)>1 else HERE/'bulk-L2.json'),fun)
