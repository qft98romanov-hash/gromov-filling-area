"""Optimize a single correction with separate conditional PSD witnesses per angular cell."""
import warnings,sys,json
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.linalg import cho_factor,cho_solve,LinAlgError
from conditional import details
from torus_opt import construct,Q,sig
from optimize_cap import basefile
from verify_branch import verify

def local(B,v,cs,der):
    m=len(B);n=m-1;k=len(cs);d,t=v[:m],v[m:]
    cut=np.array([c[3] for c in cs]);gap=1-d.sum()+cut@t
    if gap<=0 or np.any(t<=0):return np.inf
    H=B*0.5j;I=np.arange(m);H[I,I]=d
    us=np.array([c[0] for c in cs],dtype=int);vs=np.array([c[1] for c in cs],dtype=int)
    co=np.array([c[2] for c in cs]); H[us,vs]-=co*t;H[vs,us]-=co.conj()*t
    try: C,L=cho_factor(H,lower=True)
    except LinAlgError: return np.inf
    f=-(2*np.log(C.diagonal().real).sum()+np.log(gap)+np.log(t).sum())
    if not der:return f
    Z=cho_solve((C,L),np.eye(m));u=Z[n,:n];zd=Z.diagonal().real
    bc=np.r_[np.ones(m),-cut]
    g=np.r_[-zd,2*(co*Z[vs,us]).real-1/t]+bc/gap;gc=-u.imag
    hh=np.zeros((m+k,m+k));hh[:m,:m]=abs(Z)**2
    hc=np.zeros((m+k,n));hc[:m,:]=(Z[:,:n]*Z[n,:m,None]).imag
    hcc=(Z[n,n].real*Z[:n,:n].real-(u[:,None]*u[None,:]).real)/2
    for h,(i,j,r,_) in enumerate(cs):
        S=r*np.outer(Z[:,i],Z[j,:])+r.conjugate()*np.outer(Z[:,j],Z[i,:])
        hh[:m,m+h]=hh[m+h,:m]=-S.diagonal().real
        hh[m:,m+h]=2*(co*S[vs,us]).real
        hh[m+h,m+h]+=1/t[h]**2
        hc[m+h,:]=-S[n,:n].imag
    hh+=np.outer(bc,bc)/(gap*gap)
    return f,g,gc,hh,hc,hcc

def objective(c,vs,arcs,mu,der):
    B=construct(c);f=-(sig@c)/mu
    if not der:
        for v,cs in zip(vs,arcs):
            q=local(B,v,cs,False)
            if not np.isfinite(q):return np.inf
            f+=q
        return f
    cg=-sig/mu;ch=np.zeros((len(c),len(c)));lg=[];lh=[]
    dgparts=[];rhs=[]
    for v,cs in zip(vs,arcs):
        p=local(B,v,cs,True)
        if not isinstance(p,tuple):raise ArithmeticError('bad starting point')
        v0,g,gc,hh,hc,hcc=p
        hC=cho_factor(hh,lower=True);sol=cho_solve(hC,np.column_stack((g,hc)))
        f+=v0;cg+=gc-hc.T@sol[:,0];ch+=hcc-hc.T@sol[:,1:];lg.append(sol[:,0]);lh.append(sol[:,1:]);dgparts.append(g);rhs.append(gc)
    ch=(ch+ch.T)/2
    sc=cho_solve(cho_factor(ch,lower=True),-cg)
    sl=[-a-b@sc for a,b in zip(lg,lh)]
    slope=sum(g@v for g,v in zip(dgparts,sl))+(-sig/mu+sum(rhs))@sc
    return f,sc,sl,slope

def run(inputfile,outputfile):
    data=json.loads(Path(inputfile).read_text());c=np.array(data['c'])/Q;arcs=[];vs=[]
    mapping={tuple(p['path']):tuple(p['pair']) for p in data['splits']}
    for l in data['leaves']:
        path=l['path'];arcs.append(details([(*mapping[tuple(path[:i])],j) for i,j in enumerate(path)]))
        vs.append(np.r_[l['d'],l['t']]/Q)
    best=sig@c
    for mu in (3e-5,1e-5,3e-6,1e-6,3e-7,1e-7,3e-8,1e-8,3e-9,1e-9,3e-10,1e-10,3e-11,1e-11):
        for it in range(70):
            try:f,sc,sl,slope=objective(c,vs,arcs,mu,True)
            except LinAlgError:break
            if -slope<1e-9:break
            a=1
            while a>1e-10:
                ct=c+a*sc; vt=[v+a*dv for v,dv in zip(vs,sl)]
                if objective(ct,vt,arcs,mu,False) <=f+.02*a*slope:break
                a/=2
            if a<=1e-10:break
            c,vs=ct,vt
        print(mu,it,'sigma',sig@c,flush=True)
        if sig@c <=best:continue
        for ratio in [1-1e-8,1-1e-6,1-1e-4]:
            data['c']=np.rint(c*Q*ratio).astype(np.int64).tolist()
            for leaf,v in zip(data['leaves'],vs):
                leaf['d']=np.ceil((v[:len(c)+1]+3e-12)*Q).astype(np.int64).tolist()
                leaf['t']=np.rint(v[len(c)+1:]*Q).astype(np.int64).tolist()
            tmp=Path(outputfile+'.tmp');tmp.write_text(json.dumps(data,separators=(',',':')))
            try:
                _,extra,rho=verify(basefile,tmp)
            except AssertionError:continue
            val=float(extra)
            if val>best:
                best=val;tmp.replace(outputfile);print('exact',extra,rho,float(rho)*np.pi**2,flush=True)
            break
if __name__=='__main__':run(*sys.argv[1:])
