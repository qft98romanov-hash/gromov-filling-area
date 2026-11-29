"""Sparse normal-equation primal-dual LP solver; resulting rows are certified separately."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy import sparse
from types import SimpleNamespace

import ctypes
from pathlib import Path
normal=ctypes.CDLL(str(Path(__file__).resolve().parent/'normal.so')).normal
normal.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*5
ptr=lambda q:q.ctypes.data_as(ctypes.c_void_p)
def solve(A,c,iterations=47,verbose=False,start_x=None,start_y=None):
 A=sparse.vstack([A,sparse.eye(len(c)),-sparse.eye(len(c))],format='csr');at=A.T.tocsr();N=len(c);M=A.shape[0]; x=np.zeros(N);s=np.ones(M); y=np.full(M,0.9/M);best=np.inf;out=None
 A.sort_indices();B=np.empty((N,N));arr=[ptr(q) for q in (A.indptr,A.indices,A.data)]
 if start_x is not None:
  x=np.array(start_x)/max(1.,np.max(A@start_x))*.95;s=1-A@x
 if start_y is not None:
  y[:len(start_y)]=.98*start_y+.02/M;y[len(start_y):]=.02/M
 ii=np.arange(N);step=lambda q,v: min(1.,float(np.min(-v[q<0]/q[q<0],initial=2.)))
 for it in range(iterations):
  rd=c-at@y; mu=(s@y)/M;gain=y.sum()+np.sum(np.abs(rd));
  if gain<best: best=gain;out=SimpleNamespace(x=x.copy(),y=y.copy(),upper=gain)
  if verbose and it%5==0:print('ip',it,best*np.pi**2,np.sum(abs(rd)),mu,flush=True)
  if M*mu+np.sum(abs(rd))<2e-7:break
  dd=y/s;normal(N,M,*arr,ptr(dd),ptr(B));dia=np.sqrt(np.maximum(1e-14,B.diagonal()));B/=dia[:,None];B/=dia[None,:];
  try: chol=cho_factor(B,lower=True,check_finite=False)
  except Exception:
   B[ii,ii]+=1e-12;chol=cho_factor(B,lower=True,check_finite=False)
  def grad(rc):
   z=rc/s; dx=cho_solve(chol,(rd-at@z)/dia,check_finite=False)/dia;ds=-(A@dx);dy=z-dd*ds;return dx,ds,dy
  ds0,dy0=grad(-s*y)[1:];as0=step(ds0,s);ay0=step(dy0,y);mu0=((s+as0*ds0)@(y+ay0*dy0))/M;sigma=min(.99,max(0.,(mu0/mu)**3));dx,ds,dy=grad(-s*y+sigma*mu-ds0*dy0);ap=step(ds,s)*.997;ad=step(dy,y)*.997;x+=ap*dx;s+=ap*ds;y+=ad*dy
  if min(ap,ad)<1e-8:break
 return out
