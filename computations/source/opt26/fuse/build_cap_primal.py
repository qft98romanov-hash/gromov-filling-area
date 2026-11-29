from pathlib import Path
base=Path('capLP.py').read_text().split('print(\'base\'')[0]
p=base+'''
from scipy.optimize._highspy._core import _Highs
h=_Highs()
for k,v in (('log_to_console',False),('threads',1),('presolve','off'),('dual_feasibility_tolerance',1e-9),('primal_feasibility_tolerance',1e-9)):
 h.setOptionValue(k,v)
start=np.load(root/'primal2_candidate.npz');x0[:312]=start['x']
for d in dlist:
 d.dmax=start[f'd{d.level}'];d.sq=1/np.sqrt(d.dmax);d.slf=d.sq[:,d.j]*d.sq[:,d.k]
D0=np.array(json.loads((root/'caps/joint_fixed_cap.json').read_text())['d'])/1e12
D0/=D0.sum()
y0=np.r_[x0[:-1],D0];nvar=len(y0);idx=np.arange(nvar,dtype=np.int32)
def limits(y,r):
 lo=y.copy();hi=y.copy()
 lo[:312]-=.00012*r;hi[:312]+=.00012*r
 lo[312:368]-=.0008*r;hi[312:368]+=.0008*r
 lo[368:]=np.maximum(0.0000001,lo[368:]-.001*r);hi[368:]+=.001*r
 return lo,hi
lo,hi=limits(y0,1);h.addVars(nvar,lo,hi);h.changeColsCost(nv,np.arange(nv,dtype=np.int32),-obj)
h.addRow(1.,1.,57,np.arange(368,nvar,dtype=np.int32),np.ones(57))
y=y0.copy()
def test(d,y):
 cand=np.r_[y[:nv],0]
 x=cand[d.ids[:-1]%(nv+1)]*d.mul/4
 H=np.zeros((d.m,d.n,d.n),dtype=np.complex128)
 H[:,d.j,d.k]=1j*d.slf*x[d.rr]*0.5
 H+=H.conj().transpose(0,2,1)
 vals,V=np.linalg.eigh(H);u=V[:,:,0]*d.sq
 pp=(u[:,d.j].conj()*u[:,d.k]).imag*d.muls/4
 a=np.zeros((d.m,nv+1));np.add.at(a,(np.arange(d.m)[:,None],d.jids),pp)
 return -vals[:,0],a[:,:-1]
def local(y):
 d=dc;cand=np.r_[y[:nv],0];w=cand[d.ids[:-1]%(nv+1)]*d.mul/4
 H=np.zeros((57,57),dtype=np.complex128);H[d.j,d.k]=.5j*w[d.rr[0]];H+=H.conj().T;H+=np.diag(y[nv:])
 ls,U=np.linalg.eigh(H)
 lmin=min(0.,ls[0]);newD=(y[nv:]-lmin)/(1-57*lmin)
 for m in range(min(10,np.searchsorted(ls,0.000001)+1)):
  v=U[:,m];val=(v[d.j].conj()*v[d.k]).imag*d.muls[0]/4
  coef=np.zeros(nv+1);np.add.at(coef,d.jids[0],val)
  row=np.r_[coef[:-1],-abs(v)**2]
  h.addRow(-np.inf,0.,len(row),idx,row)
 return (1-57*lmin),newD
best=0;count=0
for it in range(230):
 norms=[]
 for d in dlist:
  norm,A=test(d,y);norms.append(norm.max());sel=np.flatnonzero(norm>(.997 if not it else 1.+1e-9))
  if len(sel)>250 and it:sel=sel[np.argsort(norm[sel])[-250:]]
  if len(sel):
   S=csr_matrix(A[sel]);n=len(sel);h.addRows(n,np.full(n,-np.inf),np.ones(n),S.nnz,S.indptr,S.indices,S.data)
 nc,localD=local(y);norms.append(nc);worst=max(norms)
 score=obj@y[:nv]*np.pi**2/worst
 if score>best:
  best=score;save=dict(x=y[:nv]/worst,area=score,worst=worst,dcap=localD)
  for d in dlist:save[f'd{d.level}']=d.dmax
  np.savez(root/'fullcap_primal_candidate.npz',**save)
 print(it,'area',round(score,9),'best',round(best,9),'cap trace',round(localD[-1],7),'norms',np.round(norms,7),'time',round(time.monotonic()-t0,1),flush=True)
 h.run();s=h.getSolution();ylp=np.array(s.col_value);fit=-h.getObjectiveValue()*np.pi**2
 z=np.load(root/'fullcap_primal_candidate.npz');besty=np.r_[z['x'],z['dcap']]
 if it in (7,15,25,35,45,60,75,90,115,140,170,195):
  lo,hi=limits(besty,min(3,1+.01*it));h.changeColsBounds(nvar,idx,lo,hi)
 if it%5==0:y=.85*besty+.15*ylp
 elif it%5==2:y=.5*besty+.5*ylp
 else:y=ylp
'''
Path('fullcap_primal.py').write_text(p)
