import sys,time
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from scipy.sparse import csr_matrix
from scipy.optimize._highspy._core import _Highs
stime=time.monotonic();typ=sys.argv[1];tag=sys.argv[2];startfile=sys.argv[3] if len(sys.argv)>3 else None;iters=int(sys.argv[4]) if len(sys.argv)>4 else 160
D=[]
for l in range(3):
 a=np.load(f'{typ}{l}.npz'); q=SimpleNamespace(**{k:a[k] for k in a.files});q.n=int(q.n);q.j,q.k=np.triu_indices(q.n,1);q.M=len(q.rr);q.id=q.ids[q.rr].astype('int16');q.factor=(1./np.maximum(q.den,1))[q.rr];q.factor[q.id<0]=0;D.append(q)
nv=D[-1].ids.max()+1;obj=np.bincount(D[-1].ids+1,D[-1].weight/np.maximum(D[-1].den,1),minlength=nv+1)[1:]*np.pi**2/(128*56**2);seed=np.zeros(nv)
for q in D:
 j=q.den==1;seed[q.ids[j]]=q.p[j];q.id[q.id<0]=nv;q.d/=q.d.sum(1)[:,None];q.sq=1/np.sqrt(q.d);q.fx=.5*q.factor*q.sq[:,q.j]*q.sq[:,q.k];q.use=np.ones(q.M,dtype=bool);q.sel_count=0
if startfile:
 s=np.load(startfile);seed=s['x'];
 if 'd0' in s:
  for l,q in enumerate(D):q.d=s[f'd{l}'];q.sq=1/np.sqrt(q.d);q.fx=.5*q.factor*q.sq[:,q.j]*q.sq[:,q.k]
print('begin',nv,sum(q.M for q in D),obj@seed,flush=True)

def evaluate(q,x,ix,vectors=True):
 H=np.zeros((len(ix),q.n,q.n),dtype=complex);H[:,q.j,q.k]=1j*q.fx[ix]*x[q.id[ix]];H+=H.conj().swapaxes(1,2)
 if not vectors: return -np.linalg.eigvalsh(H)[:,0],None
 vals,v=np.linalg.eigh(H);return -vals[:,0],v[:,:,0]

def cut(q,ix,vec):
 v=q.sq[ix]*vec; edge=(v[:,q.j].conj()*v[:,q.k]).imag*q.factor[ix];rows=np.zeros((len(ix),nv+1));np.add.at(rows,(np.arange(len(ix))[:,None],q.id[ix]),edge);return rows[:,:-1]

def high():
 lp=_Highs()
 for k,v in [('threads',1),('log_to_console',False),('presolve','off'),('dual_feasibility_tolerance',1e-8),('primal_feasibility_tolerance',1e-9)]:lp.setOptionValue(k,v)
 return lp
lp=high();idx=np.arange(nv,dtype=np.int32);lim=.00010;lp.addVars(nv,seed-lim,seed+lim);lp.changeColsCost(nv,idx,-obj)
def add(rows):
 A=csr_matrix(rows);l=len(rows);lp.addRows(l,np.full(l,-np.inf),np.ones(l),A.nnz,A.indptr,A.indices,A.data)
best=0;center=seed.copy();xc=seed.copy();xp=xc.copy();bestx=xc.copy();full=True;lastcenter=0;totalrows=0;lastpass=0
for it in range(iters):
    x=np.r_[xc,0];worst=0;data=[];tt=time.monotonic();full=(it%12==0) or (it<=1)
    for q in D:
        goodmask=np.arange(q.M) if full else np.flatnonzero(q.use);chunks=[]
        for j in range(0,len(goodmask),500):
            ids=goodmask[j:j+500];n,_=evaluate(q,x,ids,False);chunks.append(n)
        norms=np.concatenate(chunks);worst=max(worst,norms.max());
        if full:
            new=(norms>.9990);q.use=np.zeros(q.M,dtype=bool);q.use[goodmask[new]]=True;q.use[goodmask[np.argsort(norms)[-min(30,len(norms)):]]]=True
        threshold=.9994 if it==0 else 1.000000003
        ids0=np.flatnonzero(norms>threshold)
        if len(ids0)>190: # cyclically sample some just-above-threshold rows as well as the worst
            order=np.argsort(norms[ids0]);ids0=ids0[np.r_[order[-140:],order[:-140:max(1,(len(order)-140)//50)]]]
        ids=goodmask[ids0]
        if len(ids):
            nu,vec=evaluate(q,x,ids);a=cut(q,ids,vec);assert np.max(np.abs(a@xc-nu))<1e-8;data.append(a)
    if full or obj@xc/max(worst,1.)>best+1e-6:
        if not full:
            for q in D:
                skip=np.flatnonzero(~q.use)
                for j in range(0,len(skip),800):
                    ix=skip[j:j+800];n,_=evaluate(q,x,ix,False);worst=max(worst,n.max());q.use[ix[n>.9995]]=True
        value=obj@xc/max(worst,1.)
        if value>best:
            best=value;bestx=xc/max(worst,1.);np.savez(f'{tag}-best',x=bestx,area=best,**{f'd{j}':q.d for j,q in enumerate(D)})
    for a in data:add(a);totalrows+=len(a)
    print(it,round(best,9),round(obj@xc,8),round(worst,7),[int(q.use.sum()) for q in D],totalrows,round(time.monotonic()-stime,1),flush=True)
    if it in (6,14,25,40,57,76,95,120,145):
        center=bestx.copy();lim=min(.001,lim*1.4);lp.changeColsBounds(nv,idx,center-lim,center+lim)
    lp.run();xp=np.array(lp.getSolution().col_value)
    blend=.55 if it%4==2 else .85
    xc=bestx+blend*(xp-bestx)
