"""Body-supported exact three-coordinate perturbations on the 14-grid, first derivatives."""
from pathlib import Path
import json,sys,numpy as np
w=Path(__file__).resolve().parent;root=w.parents[2];p=root/'opt27/upper'/sys.argv[1];cert=json.loads(p.read_text());seed=np.load(root/'opt27/joint/high/snap_deeper.npz');f=np.load(root/'opt27/bulk/real0.npz');g=f['grid']/8;grid=f['rr'];ids=f['ids'];xx=seed['x'];n=14;ii=np.arange(n);jj=(ii+7)%(2*n);j,k=np.triu_indices(n,1);cross=lambda u,v:u[...,0]*v[...,1]-u[...,1]*v[...,0];weighted=[];scores=[];rs=[];sigmas=[];Q=[]
for l,idx,labels,vec,mu in cert['rows']:
 if l:continue
 z=np.asarray(vec)/1e5;det=cross(z[j],z[k]);W=xx[ids[grid[idx]]];sg=np.sign(det@W);score=abs(det@W);xx0=(g[np.array(labels)]+g[np.array(labels)+1])/2;X=np.r_[xx0,-xx0];Z=np.vstack([z,-z]);qt=[];ng=[]
 for which in range(2):
  x=X[ii];y=X[jj];active=(abs(x)<2)&(abs(y)<2);A=(np.maximum(2-abs(x),0) if not which else np.maximum(0,1-abs(abs(x)-1)));ad=(-np.sign(x) if not which else np.sign(x)*np.sign(1-abs(x)))*active;B=np.sign(y)*np.maximum(0,1-abs(abs(y)-1));bd=active*np.sign(1-abs(y));
  for q in range(1,7):
   end=Z[(ii+q)%(2*n)]+Z[(ii-q)%(2*n)];small=np.array([cross(Z[ii],end),cross(Z[jj],end)]);qt.append(sg*np.sum(ad*B*small[0]+A*bd*small[1]));ng.append(abs(np.sum(ad*B*small[0]))+abs(np.sum(A*bd*small[1])))
 Q.append(qt);scores.append(score);sigmas.append(mu/1e11);rs.append(idx)
A=np.array(Q);y=np.array(sigmas);s=np.array(scores);print('base tests',len(s),'mass',y.sum(),'cols',12,'support',np.count_nonzero(abs(A).sum(1)>0));print('weighted ternary gradients',np.round(y@A,5));
for tol in [.99,.995,.999]:
 q=s>=tol;print(tol,'support',q.sum(),'nonzero',np.sum(abs(A[q]).sum(1)>0),'weighted gradients',np.round(y[q]@A[q],5))
np.savez(w/'probe.npz',A=A,y=y,s=s,rows=rs)
