"""Optimize a dyadic extension of an existing certificate in the endpoint band."""
import sys,json,os,bisect
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy import sparse
import clarabel
from geom import profiles
from weights import key
from itertools import combinations

from geom import levels

def solve(parent,n,grid,band):
    weight,pats,inh,new=levels(parent,n,grid,band)
    N=len(new)+1
    T=parent['T']; top=parent['p']
    codes={idx:(v,1.) for v,idx in enumerate(new)}
    codes.update({idx:(N-1,0 if old is None else top[old]/(2*T)) for idx,old in inh})
    print(n,'vars',len(new),'patterns',len(pats),flush=True)
    M=len(pats); nv=N+M*n
    pairs=list(combinations(range(n),2)); rhs=[];cones=[];rr=[];cc=[];vv=[]
    def emit(i,j,v): rr.append(i);cc.append(j);vv.append(v)
    for l in range(M):
        for i in range(n):emit(l,N+l*n+i,1.)
    emit(M,N-1,1.);emit(M+1,N-1,-1.); rhs.extend([1.]*(M+1)+[0.]);cones.append(clarabel.NonnegativeConeT(M+2))
    for l,pat in enumerate(pats):
        offset=len(rhs)
        def pos(i,j):return offset+j*(j+1)//2+i
        for i in range(n):
            emit(pos(i,i),N+l*n+i,-2);emit(pos(i+n,i+n),N+l*n+i,-2)
        for edge,(i,j) in zip(pat,pairs):
            code,v=codes[edge]
            if v:
                emit(pos(i,j+n),code,2**0.5*v);emit(pos(j,i+n),code,-2**0.5*v)
        rhs.extend([0.]*(n*(2*n+1)));cones.append(clarabel.PSDTriangleConeT(2*n))
    A=sparse.csc_matrix((vv,(rr,cc)),shape=(len(rhs),nv)); q=np.zeros(nv)
    for j,x in enumerate(weight):
        var,sc=codes[j];q[var]-=x*sc/(128*n*n)
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=65;settings.max_threads=1
    settings.tol_gap_rel=1e-7;settings.tol_gap_abs=1e-7;settings.tol_feas=1e-7
    obj=clarabel.DefaultSolver(sparse.csc_matrix((nv,nv)),q,A,np.asarray(rhs),cones,settings)
    res=obj.solve()
    print(res.status,'objective',-res.obj_val*np.pi**2,flush=True)
    return np.array(res.x[:N-1]),res.x[N-1],np.array(res.x[N:]).reshape(M,n)
if __name__=='__main__':
    inp,band,gridstr,name=sys.argv[1:];parent=json.loads(Path(inp).read_text());n=2*parent['n'];band=Fraction(band)
    grid=list(map(int,gridstr.split(',')))
    w,r,d=solve(parent,n,grid,band)
    np.savez(name,w=w,r=r,d=d,grid=grid,n=n,band=float(band),parent=inp)
