from pathlib import Path
p=Path('fullcap_primal.py').read_text().replace("root/'fullcap_primal_candidate.npz'","root/'fullcap2_candidate.npz'")
p=p.replace("lo[368:]=np.maximum(0.0000001,lo[368:]-.001*r);hi[368:]+=.001*r","lo[368:]=0.00000001;hi[368:]=1.0").replace("lo[312:368]-=.0008*r;hi[312:368]+=.0008*r","lo[312:368]-=.0002*r;hi[312:368]+=.0002*r").replace("lo[:312]-=.00012*r;hi[:312]+=.00012*r","lo[:312]-=.00004*r;hi[:312]+=.00004*r")
i=p.index('y=y0.copy()');p=p[:i]+'''pd0=D0[:56]/D0[:56].sum()
for j in range(56):
 h.addRow(pd0[j],pd0[j],2,np.array([368+j,nvar-1],dtype=np.int32),np.array([1.,pd0[j]]))
''' +p[i:]
i=p.index(' lmin=min(');j=p.index(' return (1-57*lmin)',i);j=p.index('\n',j+1)
p=p[:i]+''' # Exact (to floating precision here) optimal 57-by-57 diagonal among scalar multiples
 # of the 56-dimensional old one. The last diagonal entry is determined by Schur.
 L=H.copy();L[np.diag_indices(57)]=0.
 ns=1/np.sqrt(pd0);B=L[:56,:56]*ns[:,None]*ns;ell,E=np.linalg.eigh(B)
 q=abs((E.conj().T)@(ns*L[:56,56]))**2
 lower=-ell[0];upper=lower+1.
 for step in range(56):
  mid=(lower+upper)/2
  if (q/(mid+ell)**2).sum()>1:lower=mid
  else:upper=mid
 alpha=upper+1e-12;beta=(q/(alpha+ell)).sum()
 trace=(alpha+beta);newD=np.r_[alpha*pd0,beta]/trace
 # Test eigenvectors at two metrics, including those of the Schur-optimal diagonal
 # for the current local coefficients. Necessary cuts are valid for every diagonal.
 for diag in (y[nv:],newD):
  inv=1/np.sqrt(np.maximum(diag,1e-12))
  la,V=np.linalg.eigh(L*(inv[:,None]*inv))
  for m in range(4):
   v=V[:,m]*inv
   val=(v[d.j].conj()*v[d.k]).imag*d.muls[0]/4
   coef=np.zeros(nv+1);np.add.at(coef,d.jids[0],val)
   row=np.r_[coef[:-1],-abs(v)**2];row/=np.max(np.abs(row))
   h.addRow(-np.inf,0.,len(row),idx,row)
 return trace,newD''' +p[j:]
Path('fullcap2.py').write_text(p)
