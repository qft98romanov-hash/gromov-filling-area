"""Find primal distance configurations and dual bounds for nonnegative edge weights."""
import numpy as np
from itertools import combinations
import time,bisect
from scipy.optimize import linprog
from scipy import sparse
from pathlib import Path
from fractions import Fraction
import json,sys
from geom import profiles,levels

def oracle(weights, pairs, n, steps=50, old=None):
    m=len(weights); I,J=pairs.T
    v=np.broadcast_to(np.eye(n),(m,n,n)).copy() if old is None else old.copy()
    T=np.zeros((m,n,n)); indices=np.arange(n)
    for step in range(steps+1):
        G=v@v.transpose(0,2,1)
        sn=np.sqrt(np.maximum(1e-12,(1.-G[:,I,J])*.5))
        t=weights/(2*sn)
        T[:,I,J]=t; T[:,J,I]=t; T[:,indices,indices]=0
        Tv=T@v; dv=np.sum(Tv*v,axis=-1)
        if step==steps:break
        # Scaled gradient descent on the product of spheres in R^n.
        tv=Tv-dv[:,:,None]*v
        norms=np.maximum(1e-9,np.sum(T,axis=-1)-dv)
        v-=1.4*tv/norms[:,:,None]
        v/=np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-15)
    diag=-dv
    T[:,indices,indices]=diag
    mn=np.linalg.eigvalsh(T)[:,0]
    diag=diag-np.minimum(mn,0)[:,None]+1e-10
    budget=np.sum(weights*sn/2 + t/2,axis=-1)+np.sum(diag,axis=-1)/4
    return sn,budget,t,diag,v

def setup(n,grid,path,band):
    if path:
        parent=json.loads(Path(path).read_text())
        w,pats,inh,new=levels(parent,n,grid,band)
    else:
        parent=None
        keys,w,pats=profiles(n,grid)
        new=list(range(len(keys)));inh=[]
    col=np.full(len(w),len(new),int)
    v=np.ones(len(w))
    for a,i in enumerate(new):col[i]=a
    for i,o in inh:v[i]=0 if o is None else parent['p'][o]/(2*parent['T'])
    return w,np.asarray(pats),new,inh,col,v,parent

def run(n,grid,name,path=None,band=None,seed=None,rounds=55):
    w,pats,new,inh,col,v,parent=setup(n,grid,path,band)
    k=len(w);pairs=np.array(list(combinations(range(n),2)))
    weights=np.array(w)/(128*n*n); m=len(pats)
    print('dims',n,k,len(new),m,flush=True)
    objective=np.bincount(col,weights=weights*v,minlength=len(new)+1)
    if seed:
        sd=json.loads(Path(seed).read_text()); p=np.array(sd['p'])/sd['T']
    else:
        p=np.array([1/n**2]*k)
        if parent:
            from weights import geometric_weights,key
            pkeys=sorted(geometric_weights(parent['n'],parent['grid'])[0])
            pcode={z:i for i,z in enumerate(pkeys)}
            childkeys=sorted(geometric_weights(n,grid)[0])
            corners=[4*q for q in parent['grid']]
            for e,(q,a,b) in enumerate(childkeys):
                if q%2:p[e]=0;continue
                pa=bisect.bisect_right(corners,grid[a]+grid[a+1])-1
                pb=bisect.bisect_right(corners,grid[b]+grid[b+1])-1
                p[e]=parent['p'][pcode[key(n//2,q//2,pa,pb,len(corners)-1)]]/(2*parent['T'])
    cut=[];rhs=[];best=0
    record=None;selected=np.arange(m);batch=32
    for it in range(rounds):
        local=[];cand=np.zeros(m);budget=np.zeros(m)
        diag_all=[];tt=[]
        for start in range(0,m,batch):
            rows=pats[start:start+batch]
            ss,b,t,d,_=oracle(p[rows],pairs,n,steps=20 if it%5 else 55)
            budget[start:start+len(rows)]=b
            cand[start:start+len(rows)]=np.sum(ss*p[rows],axis=1)
            score=p[rows]*ss
            # choose one cutting plane per small block
            for j in range(0,len(rows),4):
                h=j+np.argmax(cand[start+j:start+min(len(rows),j+4)])
                local.append((cand[start+h],rows[h],ss[h]))
            tt.append(t);diag_all.append(d)
        tt=np.concatenate(tt); diag_all=np.concatenate(diag_all)
        if record is not None:
            rp,rb,rt,rd=record
            def quality(a):
                b=(1-a)*rb+a*budget
                return np.dot((1-a)*rp+a*p,weights)/max(1. if parent else 0.,max(b))
            alpha=max(np.linspace(0,1,51),key=quality)
            trial=(1-alpha)*rp+alpha*p
            bt=(1-alpha)*rb+alpha*budget
            td=(1-alpha)*rt+alpha*tt;dd=(1-alpha)*rd+alpha*diag_all
        else:trial=p;bt=budget;td=tt;dd=diag_all
        norm=max(1. if parent else 0.,max(bt)); value=np.dot(trial,weights)*np.pi**2/norm
        if value>best:
            best=value
            den=10**8
            record=(trial.copy(),bt.copy(),td.copy(),dd.copy())
            pp=np.maximum(0,np.floor(den*trial)).astype('int64')
            if parent:
                for i,o in inh:pp[i]=min(pp[i],0 if o is None else den*parent['p'][o]//(2*parent['T']))
            ts=np.maximum(1,np.ceil(den*td)).astype('int64')
            ds=np.ceil(den*dd).astype('int64')+3*n+4
            out=dict(n=n,grid=grid,p=pp.tolist(),local_t=ts.tolist(),d=ds.tolist())
            if parent:out.update(parent=Path(path).name,band=band)
            Path(name).write_text(json.dumps(out,separators=(',',':')))
        print(it,round(value,8),round(best,8),round(max(budget),8),round(max(cand),8),flush=True)
        local.sort(key=lambda row: -row[0])
        for idx,(val,ids,ss) in enumerate(local):
            if idx>max(60,min(250,m//6)) or (val<.99998 and idx>3):break
            C=np.bincount(col[ids],v[ids]*ss,minlength=len(new)+1)
            cut.append(C);rhs.append(1.)
        # box proximal region; let early search take larger steps
        base=record[0][new]; radius=(.07 if n>10 else .11)/(1+.03*it)
        upper=base+radius;low=np.maximum(0,base-radius)
        # avoid infeasibility after separating an overbudget point
        low*=min(1, .999/max(budget))
        bnds=list(zip(low,upper))+[(0,1) if parent else (0,0)]
        res=linprog(-objective,A_ub=sparse.csr_matrix(cut),b_ub=rhs,bounds=bnds,method='highs', options={'threads':1})
        if not res.success:
            res=linprog(-objective,A_ub=sparse.csr_matrix(cut),b_ub=rhs,bounds=[(0,float(u)) for u in upper]+[bnds[-1]],method='highs',options={'threads':1})
        p=res.x[col]*v
if __name__=='__main__':
    run(int(sys.argv[1]),list(map(int,sys.argv[2].split(','))),sys.argv[3],
        None if sys.argv[4]=='-' else sys.argv[4],float(sys.argv[5]),None if len(sys.argv)<7 or sys.argv[6]=='-' else sys.argv[6],
        int(sys.argv[7]) if len(sys.argv)>7 else 40)
