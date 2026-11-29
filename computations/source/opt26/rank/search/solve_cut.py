"""Discover orientation-independent Riemannian calibrations via real PSD and SOC cones."""
import json, sys, math
from pathlib import Path
from itertools import combinations
import numpy as np
import scipy.sparse as sp
import clarabel
from geom import profiles, levels


def search(n, grid, name, parentpath=None, band=None, group=None):
    if parentpath:
        parent=json.loads(Path(parentpath).read_text())
        weights,patterns,inherit,new=levels(parent,n,grid,band)
        keys=list(range(len(weights)))
    else:
        keys, weights, patterns = profiles(n, grid)
        inherit=[]
    if group is not None: patterns=[patterns[i] for i in group]
    pairs = list(combinations(range(n), 2))
    k, m = len(keys), len(patterns)
    print(n, k, m, flush=True)
    ns = 3*k+m*n
    values=[]; rows=[]; cols=[]; rhs=[]; cones=[]
    def row(items,b):
        for c,v in items:
            rows.append(len(rhs));cols.append(c);values.append(v)
        rhs.append(float(b))
    for c in range(k): row([(c,-1)],0)
    for c in range(k): row([(c,1)],1)
    for idx,old in inherit:
        row([(idx,1)],0 if old is None else parent['p'][old]/(2*parent['T']))
    cones.append(clarabel.NonnegativeConeT(2*k+len(inherit)))
    for z,pattern in enumerate(patterns):
        a=[(k+c,2.) for c in pattern]+[(2*k+c,4.) for c in pattern]
        a.extend((3*k+z*n+i,1.) for i in range(n))
        row(a,4)
    cones.append(clarabel.NonnegativeConeT(m))
    for c in range(k):
        row([(k+c,-1),(2*k+c,-1)],0)
        row([(k+c,-1),(2*k+c,1)],0)
        row([(c,-1)],0)
        cones.append(clarabel.SecondOrderConeT(3))
    for z,pattern in enumerate(patterns):
        ids=dict(zip(pairs,pattern))
        for j in range(n):
            for i in range(j+1):
                if i==j:row([(3*k+z*n+i,-1)],0)
                else:row([(k+ids[i,j],-math.sqrt(2))],0)
        cones.append(clarabel.PSDTriangleConeT(n))
    A=sp.csc_matrix((values,(rows,cols)),shape=(len(rhs),ns))
    q=np.r_[-np.asarray(weights)/(128*n*n),np.zeros(ns-k)]
    s=clarabel.DefaultSettings()
    s.verbose=False;s.max_threads=1;s.max_iter=70
    s.tol_gap_rel=2e-7;s.tol_gap_abs=2e-7;s.tol_feas=1e-7
    sol=clarabel.DefaultSolver(sp.csc_matrix((ns,ns)),q,A,np.array(rhs),cones,s).solve()
    print(sol.status,sol.iterations,-sol.obj_val*np.pi**2,flush=True)
    if sol.x is None:return
    if group is not None:return np.maximum(0.,np.array(sol.x[:k]))
    Q=10**8
    w=np.maximum(np.floor(Q*np.array(sol.x[:k])),0).astype(np.int64)
    t=np.maximum(np.ceil(Q*np.array(sol.x[k:2*k])),1).astype(np.int64)
    l=[(int(a)**2+4*int(b)-1)//(4*int(b)) for a,b in zip(w,t)]
    diag=(np.ceil(Q*np.array(sol.x[3*k:]).reshape(m,n)).astype(np.int64)+2*n+100).tolist()
    for idx,old in inherit:
        w[idx]=min(w[idx],0 if old is None else (Q*parent['p'][old])//(2*parent['T']))
    upper=max(4*sum(l[e] for e in row)+2*sum(int(t[e]) for e in row)+sum(ds)
              for row,ds in zip(patterns,diag))
    denominator=max(Q if parentpath else 0,(upper+3)//4)
    data=dict(n=n,grid=grid,T=denominator,p=w.tolist(),t=t.tolist(),l=l,d=diag)
    if parentpath:data.update(parent=Path(parentpath).name,band=band)
    Path(name).write_text(json.dumps(data,separators=(',',':')))

if __name__=='__main__':
    n=int(sys.argv[1]); search(n,list(map(int,sys.argv[2].split(','))),sys.argv[3],*([] if len(sys.argv)==4 else [sys.argv[4],int(sys.argv[5])]))
