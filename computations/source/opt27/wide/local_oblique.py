"""Construct an exactly checkable local descent for an oblique, zero-flux form."""
from pathlib import Path
from fractions import Fraction
import json
import numpy as np
from scipy.optimize import minimize_scalar
P=Path(__file__).resolve().parent;f=np.load(P.parent/'bulk/real0.npz');s=np.load(P/'oblique-seed.npz');idx=13411;n=14;q=Fraction(1,2)
T=10**12
d=np.rint(s['d0'][idx]*T).astype('int64');dd=np.diag(d/T);rr=f['rr'][idx];x=s['x'];z=np.rint(T*np.where(f['den']>0,x[f['ids']]/np.maximum(1,f['den']),0)[rr]).astype('int64');i,j=np.triu_indices(n,1);w=np.zeros((n,n),np.int64);w[i,j]=z;w-=w.T.copy();ir=np.sqrt(T/d);E=np.r_[np.eye(n),-np.eye(n)];G=E[1:n+1]-E[:n];coeff=[Fraction(-8),Fraction(4),Fraction(-7,2)];lidx=[11,12,13];targets=[8,0,8];forms=[]
for i,j,c in zip(lidx,targets,coeff):
 m=np.outer(G[i],E[j]);forms.append(float(c)*(m-m.T))
forms=np.stack(forms);X=np.vstack([np.zeros(3),np.eye(3)]);B=np.einsum('bi,ijk->bjk',X-float(q),forms)
def values(t):return -np.linalg.eigvalsh(.5j*(w/T+t*B)*ir[None,:,None]*ir[None,None,:])[:,0]
opt=minimize_scalar(lambda t:values(t).max(),method='bounded',bounds=(0,.0012),options={'xatol':1e-14});lam=Fraction(int(np.rint(opt.x*10**8)),10**8);qmax=Fraction(int(np.ceil((values(float(lam)).max()+2e-9)*10**9)),10**9);base=Fraction(999999995,10**9);labels=np.fromfile(P.parent/'bulk/real0.bin','u1').reshape(-1,n)[idx];doc=dict(scale=T,n=n,bin_ticks=f['grid'].tolist(),cell=labels.tolist(),weights=z.tolist(),diagonal=d.tolist(),coefs=list(map(str,coeff)),sensors=lidx,targets=targets,q=str(q),lam=str(lam),upper=str(qmax),lower_baseline=str(base));(P/'oblique-local.json').write_text(json.dumps(doc,indent=2)+'\n');print('t',lam,'base',values(0),'new',values(float(lam)),'upper',qmax,'baseline lower',base)
