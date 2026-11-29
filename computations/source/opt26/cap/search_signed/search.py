"""Discovery solver. All delivered matrices are verified by a separate exact program."""
import os,sys,json
import numpy as np
from scipy import sparse
import clarabel
from geom import profiles
from itertools import combinations
from pathlib import Path

def solve(n,grid,pattern_list=None):
    keys,weight,patterns=profiles(n,grid)
    if pattern_list is not None: patterns=[patterns[i] for i in pattern_list]
    size=len(keys); m=len(patterns); variables=size+m*n
    print('keys, patterns:',size,m,flush=True)
    pairs=list(combinations(range(n),2))
    rows=[]; cols=[]; entries=[]; rhs=[]; cones=[]
    def emit(v,l,c):
        rows.append(v);cols.append(l);entries.append(c)
    for z in range(m):
        for i in range(n):emit(z,size+z*n+i,1.)
    rhs.extend([1.]*m);cones.append(clarabel.NonnegativeConeT(m))
    for z,pattern in enumerate(patterns):
        offset=len(rhs)
        def index(i,j):
            return offset+j*(j+1)//2+i
        for i in range(n):
            emit(index(i,i),size+z*n+i,-2)
            emit(index(i+n,i+n),size+z*n+i,-2)
        for c,(i,j) in zip(pattern,pairs):
            emit(index(i,j+n),c,2**0.5)
            emit(index(j,i+n),c,-2**0.5)
        k=2*n*(2*n+1)//2
        rhs.extend([0.]*k);cones.append(clarabel.PSDTriangleConeT(2*n))
    A=sparse.csc_matrix((entries,(rows,cols)),shape=(len(rhs),variables))
    q=np.r_[-np.asarray(weight)/(128*n*n),np.zeros(m*n)]
    settings=clarabel.DefaultSettings()
    settings.verbose=False;settings.max_iter=65;settings.max_threads=1
    settings.tol_gap_rel=2e-7;settings.tol_gap_abs=2e-7;settings.tol_feas=1e-7
    obj=clarabel.DefaultSolver(sparse.csc_matrix((variables,variables)),q,A,np.asarray(rhs),cones,settings)
    sol=obj.solve()
    print(sol.status,sol.iterations,-sol.obj_val*np.pi**2,flush=True)
    return np.array(sol.x[:size]),np.array(sol.x[size:]).reshape(m,n)

if __name__=='__main__':
    n=int(sys.argv[1]);grid=list(map(int,sys.argv[2].split(','))); name=sys.argv[3]
    w,d=solve(n,grid)
    np.savez(name,n=n,grid=grid,w=w,d=d)
