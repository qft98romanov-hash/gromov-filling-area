"""Optimize coefficients by cutting-plane separation of elliptope witnesses."""
from active import diagonal
import clarabel,bisect
from weights import key
from geom import profiles,levels
from scipy.optimize import linprog
from scipy import sparse
from itertools import combinations
import json,sys,time,os
from pathlib import Path
import numpy as np

def discover(n,grid,band,name,parent=None,iterations=75):
    if parent is None:
        keys,weights,patterns=profiles(n,grid);new=list(range(len(keys)));inh=[]
    else: weights,patterns,inh,new=levels(parent,n,grid,band)
    patterns=np.asarray(patterns);view=patterns.shape[0]
    var_n=len(new)+(parent is not None)
    obj=np.zeros(var_n)
    # Convert a pattern edge coefficient to its variable index and multiplier.
    idx=np.zeros(len(weights),dtype=int);mul=np.zeros(len(weights),dtype=float)
    for i,j in enumerate(new):idx[j]=i;mul[j]=1
    for j,old in inh:
        idx[j]=var_n-1
        if old is not None: mul[j]=parent['p'][old]/(2*parent['T'])
    np.add.at(obj,idx,np.asarray(weights)*mul/(128*n*n))
    codes=idx[patterns]; factors=mul[patterns]
    print('start',n,var_n,len(patterns),flush=True)
    constraints=set();cuts=[];bounds=[(-1,1)]*len(new)+([(0,1)] if parent else [])
    p1,p2=np.triu_indices(n,1); di=np.arange(n)
    t0=time.monotonic();best=0;stored=None;last=None
    reference=np.zeros(var_n)
    initial_file=os.environ.get('SEED')
    if parent:
        pn=parent['n']; pg=parent['grid']
        parentkeys=profiles(pn,pg,parent.get('band'))[0];pcode={x:i for i,x in enumerate(parentkeys)}
        finestkeys=profiles(n,grid,band)[0]
        for var,idx_new in enumerate(new):
            k,u,b=finestkeys[idx_new]
            if k%2:continue
            a=bisect.bisect_right([4*x for x in pg],grid[u]+grid[u+1])-1
            z=bisect.bisect_right([4*x for x in pg],grid[b]+grid[b+1])-1
            reference[var]=parent['p'][pcode[key(pn,k//2,a,z,len(pg)-1)]]/(2*parent['T'])
        reference[-1]=1.
        if initial_file:
            seed=json.loads(Path(initial_file).read_text())
            assert seed['grid']==grid and seed['parent']==parent['_file']
            for var,j in enumerate(new):reference[var]=seed['p'][j]/seed['T']
            reference[-1]=2*parent['T']*seed['rnum']/seed['T']
    elif initial_file:
        base=json.loads(Path(initial_file).read_text());pg=base['grid']
        parentkeys=profiles(n,pg,base.get('band'))[0];pcode={x:i for i,x in enumerate(parentkeys)}
        for var,(k,u,b) in enumerate(keys):
            a=bisect.bisect_right(pg,(grid[u]+grid[u+1])/2)-1
            z=bisect.bisect_right(pg,(grid[b]+grid[b+1])/2)-1
            reference[var]=base['p'][pcode[key(n,k,a,z,len(pg)-1)]]/base['T']
    penalty=np.ones(var_n)*float(os.environ.get('PEN','3'))
    if parent:penalty[-1]=0.2
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1
    hist=0
    xref=reference.copy()
    
    for it in range(int(os.environ.get("STEPS",iterations))):
        co=sparse.vstack(cuts,format='csr') if cuts else None
        identity=sparse.eye(var_n,format='csr')
        mat=sparse.vstack([x for x in (co,identity,-identity) if x is not None],format='csc')
        y=np.r_[np.ones(co.shape[0]) if cuts else [],np.ones(var_n),-[q[0] for q in bounds] if False else np.array([-q[0] for q in bounds])]
        if it==0: v=xref.copy()
        else:
            qp=clarabel.DefaultSolver(sparse.diags(penalty,format='csc'),-obj-penalty*xref,mat,y,[clarabel.NonnegativeConeT(len(y))],settings)
            v=np.array(qp.solve().x)
        val=np.dot(v,obj)
        p=v[idx]*mul
        budget=np.zeros(view); d=np.zeros((view,n)); dual_cuts=[]
        mu=max(.0000006,.0003*1.5**(-it))
        for start in range(0,view,300):
            tag=slice(start,min(start+300,view));pat=patterns[tag];dd=diagonal(p,pat,end=mu)
            # Rebuild dual witness G from the positive definite primal matrix
            H=np.zeros((len(pat),n,n),dtype=complex)
            H[:,p1,p2]=1j*p[pat]/2
            H+=np.swapaxes(H.conj(),1,2);H[:,di,di]=dd
            inv=np.linalg.inv(H)
            scale=np.sqrt(np.maximum(inv[:,di,di].real,1e-15))
            dot=-np.imag(inv[:,p1,p2]) / (scale[:,p1]*scale[:,p2])
            ub=dd.sum(axis=1); d[tag]=dd;budget[tag]=ub
            for z in np.flatnonzero(np.sum(dot*p[pat],axis=1)>1.0000001):
                coef=np.bincount(codes[start+z],weights=dot[z]*factors[start+z],minlength=var_n)
                dual_cuts.append((np.dot(coef,v),coef))
        maximum=max(budget.max(),v[-1] if parent else 0)
        lower=val*np.pi*np.pi/maximum
        if lower>best:
            best=lower; stored=(v.copy(),d.copy()); xref=v/max(1.,maximum); 
            if parent: np.savez(name,n=n,grid=grid,w=v[:-1],r=v[-1],d=d,band=band,parent=parent['_file'])
            else:np.savez(name,n=n,grid=grid,w=v,d=d)
        if it%3==0 or not dual_cuts:
            print(it,len(dual_cuts),'objective',val*np.pi*np.pi,'norm',maximum,'certificate',lower,'best',best,'time',round(time.monotonic()-t0,2),flush=True)
        if it>0 and not dual_cuts: penalty*=.5
        if it>0 and not dual_cuts and np.max(penalty)<.01:break
        dual_cuts.sort(key=lambda x:-x[0]); choice=dual_cuts[:min(max(120,3*var_n),len(dual_cuts))]
        newcuts=[]
        for _,row in choice:
            k=np.round(row,8).tobytes()
            if k not in constraints:constraints.add(k);newcuts.append(row)
        if newcuts: cuts.append(sparse.csr_matrix(newcuts))
    return best
if __name__=='__main__':
    n=int(sys.argv[1]);grid=list(map(int,sys.argv[2].split(','))); parent=None;band=0
    if sys.argv[4]!='none':
        parent=json.loads(Path(sys.argv[4]).read_text());parent['_file']=sys.argv[4];band=float(sys.argv[5])
    discover(n,grid,band,sys.argv[3],parent)
