from pathlib import Path
import json,sys,bisect,os
import numpy as np
from itertools import combinations
from scipy import sparse
from scipy.optimize import linprog
from geom import levels,profiles
from weights import geometric_weights,key
from vector import oracle
base=Path(__file__).resolve().parent
Q=10**8
path=base/sys.argv[1]
source=json.loads(path.read_text())
wd=sys.argv[2]; band=int(sys.argv[3])
if band==0:
    parent=None; n=source['n']; grid=source['grid']
    _,w,rows=profiles(n,grid)
    rows=np.array(rows); p=np.array(source['p'])/source['T']; ub=np.ones(len(w)); inh=[]
else:
    parent=source; n=2*parent['n']; basegrid={2*v for v in parent['grid']}
    sub=int(sys.argv[4]) if len(sys.argv)>4 else 8
    edge=int(sys.argv[5]) if len(sys.argv)>5 else int(band+2)
    grid=sorted(basegrid|{s*v for s in (-1,1) for v in range(4*n-8*edge,4*n+1,sub)})
    w,rows,inh,new=levels(parent,n,grid,band)
    pkeys=sorted(geometric_weights(parent['n'],parent['grid'])[0]); pcode=dict(zip(pkeys,range(len(pkeys))))
    keys=sorted(geometric_weights(n,grid)[0]); pg=[4*v for v in parent['grid']]
    p=np.zeros(len(keys))
    for i,(s,a,b) in enumerate(keys):
        if s%2:continue
        pa=bisect.bisect_right(pg,sum(grid[a:a+2]))-1
        pb=bisect.bisect_right(pg,sum(grid[b:b+2]))-1
        p[i]=parent['p'][pcode[key(n//2,s//2,pa,pb,len(pg)-1)]]/(2*parent['T'])
    ub=np.ones(len(w))
    for i,o in inh: ub[i]=p[i]
w=np.array(w)/(128*n*n); rows=np.array(rows); m,k=len(rows),len(w)
pairs=np.array(list(combinations(range(n),2)))
live=np.flatnonzero(ub>0); c=len(live)
points=np.array([0.,.04,.1,.2,.34,.5,.65,.76,.85,.92,1,1.08,1.17,1.28,1.42,1.65,2.,2.5,3.25,4.,5.,6.,8.])
secants=sparse.vstack([sparse.hstack([(a+b)*sparse.eye(c),-sparse.eye(c)]) for a,b in zip(points,points[1:])],format='csr')
rhs=np.concatenate([np.full(c,a*b) for a,b in zip(points,points[1:])])
rng=np.random.default_rng(1204887)
v0=rng.normal(size=(m,n,6)) if n>32 else None
if v0 is not None: v0/=np.linalg.norm(v0,axis=2,keepdims=True)
oldtt=olddd=None
best=0
seedpath=os.environ.get('CAL_SEED')
if seedpath:
    ss=json.loads(Path(seedpath).read_text())
    if ss['n']==n and ss['grid']==grid:
        p=np.minimum(np.array(ss['p'])/ss.get('T',Q),ub)
        if 'local_t' in ss:oldtt=np.array(ss['local_t'])/ss.get('T',Q); olddd=np.array(ss['d'])/ss.get('T',Q)
print(m,k,c,flush=True)
for it in range(125):
    minx=max(.000045, .0020*(.89**it)) if it<35 else (.00009 if it%10 else .0004)
    centre=np.where(ub>0,np.maximum(minx,p),0)
    scale=centre.copy()
    tr=[];dr=[];vr=[]
    for i in range(0,m,32):
        s,b,t,d,vv=oracle(centre[rows[i:i+32]],pairs,n,steps=(100 if it%6==0 else 35) if n>32 else (180 if it%6==0 else 45),old=None if v0 is None else v0[i:i+32])
        tr.append(t);dr.append(d);vr.append(vv)
    tt=np.concatenate(tr);dd=np.concatenate(dr);v0=np.concatenate(vr)
    tt=np.maximum(1.e-12,tt)
    if oldtt is not None:
        theta2=p[rows]**2
        cost1=(theta2/(4*tt)+tt/2).sum(1)+dd.sum(1)/4
        cost0=(theta2/(4*oldtt)+oldtt/2).sum(1)+olddd.sum(1)/4
        use=cost0+2e-7<cost1
        tt[use]=oldtt[use];dd[use]=olddd[use]
    oldtt=tt;olddd=dd
    coeffs=scale[rows]**2/(4*tt)
    A=sparse.coo_matrix((coeffs.ravel(),(np.repeat(np.arange(m),rows.shape[1]),rows.ravel())),shape=(m,k)).tocsr()[:,live]
    limit=1.-np.sum(tt,axis=1)/2-np.sum(dd,axis=1)/4
    A=sparse.vstack([sparse.hstack([sparse.csr_matrix((m,c)),A]),secants],format='csr')
    bounds=list(zip(np.zeros(c),np.minimum(8.,ub[live]/scale[live])))+[(0,None)]*c
    res=linprog(-np.r_[w[live]*scale[live],np.zeros(c)], A_ub=A, b_ub=np.r_[limit,rhs],bounds=bounds,method='highs',options={'threads':1})
    if not res.success:
        print('problem',res.message, min(limit),flush=True)
        v0=None; p*=.99999;continue
    p[live]=np.maximum(0,res.x[:c])*scale[live]
    actual=(p[rows]**2/(4*tt)).sum(1)+np.sum(tt,axis=1)/2+np.sum(dd,axis=1)/4
    norm=max(max(actual),1.); val=w@p*np.pi**2/norm
    print(it,round(val,9),round(norm,10),round(np.max(abs(p-centre)),7),flush=True)
    if val>best:
        best=val
        pp=np.maximum(0,np.floor(Q*p)).astype('int64')
        for i,o in inh:pp[i]=min(pp[i],0 if o is None else Q*parent['p'][o]//(2*parent['T']))
        ts=np.maximum(1,np.ceil(Q*tt)).astype('int64')
        ds=np.ceil(Q*dd).astype('int64')+3*n+4
        out=dict(n=n,grid=grid,p=pp.tolist(),local_t=ts.tolist(),d=ds.tolist())
        if parent is not None: out.update(parent=path.name,band=band)
        tmp=base/(wd+'.tmp');tmp.write_text(json.dumps(out,separators=(',',':')));tmp.replace(base/(wd+'.json'))
