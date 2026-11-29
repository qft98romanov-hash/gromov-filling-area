"""Joint dyadic certificate search: linear inner approximation with exact upward secants."""
from pathlib import Path
from itertools import combinations
import sys,json
import numpy as np
from scipy import sparse as S
from scipy.optimize import linprog
base=Path(__file__).resolve().parent
from geom import profiles,levels
from vector import oracle
from types import SimpleNamespace
levels_data=[]
Q=10**8
for arg in sys.argv[1:]:
    source=json.loads((base/arg).read_text()); n=source['n'];g=source['grid']
    par=levels_data[-1] if levels_data else None
    if par is None:
        _,w,rows=profiles(n,g); inh=[]
    else:
        w,rows,inh,_=levels(par.source,n,g,source['band'])
    q=source.get('T',Q);p=np.array(source['p'])/q
    rr=np.array(rows);m,k=rr.shape[0],len(w)
    live=np.array([x for x in range(k) if x not in {idx for idx,z in inh if z is None}])
    ix=np.full(k,-1); ix[live]=np.arange(len(live))
    d=SimpleNamespace(source=source,n=n,grid=g,weights=np.array(w)/(128*n*n),rr=rr,p=p,inh=inh,live=live,
                      ix=ix,k=k,m=m,tt=np.array(source['local_t'])/q,dd=np.array(source['d'])/q, pairs=np.array(list(combinations(range(n),2))))
    d.v0=np.random.default_rng(n).normal(size=(m,n,min(n,7)))
    d.v0/=np.linalg.norm(d.v0,axis=2,keepdims=True)
    d.off=sum(len(x.live) for x in levels_data);levels_data.append(d)
c=sum(len(d.live) for d in levels_data)
print('total',c,[(d.n,d.m) for d in levels_data],flush=True)
pts=[0,.03,.1,.2,.35,.5,.65,.78,.87,.94,1,1.07,1.16,1.27,1.47,1.8,2.5,4,8]
sec=S.vstack([S.hstack([(a+b)*S.eye(c),-S.eye(c)]) for a,b in zip(pts,pts[1:])],format='csr')
secrhs=np.concatenate([np.full(c,a*b) for a,b in zip(pts,pts[1:])])
best=0
for it in range(100):
    matrices=[];limits=[];relations=[];objectives=[];bounds=[]; seeds=[]
    for level,d in enumerate(levels_data):
        n=d.n; rr=d.rr
        d.scale=np.zeros_like(d.p)
        d.scale[d.live]=np.maximum(d.p[d.live],max(.000025,.0007*.9**it))
        Ts=[];Ds=[];Vs=[]
        for i in range(0,d.m,64):
            s,b,t,dd,v=oracle(d.scale[rr[i:i+64]],d.pairs,n,steps=85 if it%8==0 else 27,old=d.v0[i:i+64])
            Ts.append(t);Ds.append(dd);Vs.append(v)
        tt=np.maximum(1e-12,np.concatenate(Ts));dd=np.concatenate(Ds);d.v0=np.concatenate(Vs)
        theta2=d.p[rr]**2
        new=(theta2/(4*tt)+tt/2).sum(1)+dd.sum(1)/4
        old=(theta2/(4*d.tt)+d.tt/2).sum(1)+d.dd.sum(1)/4
        use=new+1e-8<old
        d.tt[use]=tt[use];d.dd[use]=dd[use]
        cf=d.scale[rr]**2/(4*d.tt)
        A=S.coo_matrix((cf.ravel(),(np.repeat(np.arange(d.m),rr.shape[1]),rr.ravel())),shape=(d.m,d.k)).tocsr()[:,d.live]
        matrices.append(A); limits.append(1.-d.tt.sum(1)/2-d.dd.sum(1)/4)
        if level:
            par=levels_data[level-1]
            rel=[(idx,j) for idx,j in d.inh if j is not None]
            data=[]; cols=[]; rows=[]
            for z,(child,adult) in enumerate(rel):
                cols.append(d.off+d.ix[child]);rows.append(z);data.append(d.scale[child])
                if par.ix[adult]>=0:
                    cols.append(par.off+par.ix[adult]);rows.append(z);data.append(-par.scale[adult]/2)
            relations.append(S.coo_matrix((data,(rows,cols)),shape=(len(rel),2*c)).tocsr())
        objectives.append(d.weights[d.live]*d.scale[d.live]*(1. if level==len(levels_data)-1 else .001))
        bounds+=list(zip(np.zeros(len(d.live)),np.minimum(8,1./d.scale[d.live])))
    M=S.block_diag(matrices,format='csr')
    big=S.vstack([S.hstack([S.csr_matrix((M.shape[0],c)),M]),sec]+relations,format='csr')
    rhs=np.concatenate(limits+[secrhs,np.zeros(sum(r.shape[0] for r in relations))])
    obj=-np.r_[np.concatenate(objectives),np.zeros(c)]
    res=linprog(obj,A_ub=big,b_ub=rhs,bounds=bounds+[(0,None)]*c,method='highs',options={'threads':1})
    if not res.success: print(res.message,flush=True); break
    for d in levels_data:
        d.p[d.live]=np.maximum(0,res.x[d.off:d.off+len(d.live)])*d.scale[d.live]
    vals=[d.weights@d.p*np.pi**2 for d in levels_data]
    print(it,vals,flush=True)
    if vals[-1]<=best:continue
    best=vals[-1]
    parentweights=None
    for level,d in enumerate(levels_data):
        pw=np.floor(Q*d.p).astype('int64')
        if parentweights is not None:
            for i,j in d.inh: pw[i]=min(pw[i],0 if j is None else parentweights[j]//2)
        tt=np.maximum(1,np.ceil(Q*d.tt)).astype('int64')
        dd=np.ceil(Q*d.dd).astype('int64')+3*d.n+4
        obj=dict(n=d.n,grid=d.grid,p=pw.tolist(),local_t=tt.tolist(),d=dd.tolist())
        if level:obj.update(parent='joint'+str(levels_data[level-1].n)+'.json',band=d.source['band'])
        file=base/('joint'+str(d.n)+'.json');tmp=file.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj,separators=(',',':')));tmp.replace(file)
        parentweights=pw
