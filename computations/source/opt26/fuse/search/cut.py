import sys,json,math,time,warnings
from pathlib import Path
from itertools import combinations
import numpy as np
from solve_cut import search
from vector import oracle,setup
def iterate(n,grid,path,band,name,rounds=10):
    w,pats,new,inh,col,v,parent=setup(n,grid,path,band)
    ww=np.array(w)/(128*n*n);pairs=np.array(list(combinations(range(n),2)))
    z=len(pats); group=list(np.random.default_rng(505).choice(z,min(45,z),replace=False));best=0.
    for it in range(rounds):
        pp=search(n,grid,'unused',path,band,group)
        tt=[];diag=[];bud=[]
        for a in range(0,z,28):
            s,b,t,d,_=oracle(pp[pats[a:a+28]],pairs,n,steps=50)
            tt.append(t);diag.append(d);bud.extend(b)
        tt=np.concatenate(tt);diag=np.concatenate(diag);bud=np.array(bud);norm=max(bud.max(),1. if parent else 0)
        q=(ww@pp)*np.pi**2/norm
        print('CUT',it,len(group),norm,q,'best',max(q,best),flush=True)
        if q>best:
            best=q;Q=10**8
            p=np.maximum(0,np.floor(Q*pp)).astype('int64')
            for i,o in inh:p[i]=min(p[i],0 if o is None else (Q*parent['p'][o])//(2*parent['T']))
            t=np.maximum(1,np.ceil(Q*tt)).astype('int64');d=np.ceil(Q*diag).astype('int64')+3*n+5
            obj=dict(n=n,grid=grid,p=p.tolist(),local_t=t.tolist(),d=d.tolist())
            if parent:obj.update(parent=Path(path).name,band=band)
            Path(name).write_text(json.dumps(obj,separators=(',',':')))
        remain=[i for i in np.argsort(-bud) if i not in set(group) and bud[i]>1.0001]
        if not remain:break
        group+=remain[:18]
if __name__=='__main__':
 n=int(sys.argv[1]);iterate(n,list(map(int,sys.argv[2].split(','))),None if sys.argv[3]=='-' else sys.argv[3],int(sys.argv[4]),sys.argv[5],int(sys.argv[6]))
