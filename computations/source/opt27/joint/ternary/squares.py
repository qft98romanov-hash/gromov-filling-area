from pathlib import Path
import numpy as np,json,sys,time
from scipy.optimize import linprog
w=Path(__file__).resolve().parent;root=w.parents[2];ds=[];seed=np.load(root/'opt27/joint/high/snap_deeper.npz');x=np.r_[seed['x'],0.];
for l in range(3):
 f=np.load(root/f'opt27/bulk/real{l}.npz');ii=f['ids'];dd=f['den'];n=int(f['n']);z=np.where(dd>0,x[ii]/np.maximum(dd,1),0);keys=f['keys']; ids=np.maximum(ii,0);lev=np.searchsorted([346,522],ids,side='right');ds.append((n,f['rr'],z,lev,f['weight'],f['grid']/8))
# Offsets are obtained from the three birth levels.
limits=[max(np.load(root/f'opt27/bulk/real{l}.npz')['ids'])+1 for l in range(3)];print('limits',limits,flush=True)
for l in range(3):
 f=np.load(root/f'opt27/bulk/real{l}.npz');ds[l]=(*ds[l][:3],np.searchsorted(limits[:2],f['ids'],side='right'),*ds[l][4:]);
b0=ds[-1];obj=np.bincount(b0[3],b0[2]*b0[4],minlength=3)*np.pi**2/(128*56**2);print('action',obj,obj.sum(),flush=True)
meta=json.loads((root/'opt27/upper'/sys.argv[1]).read_text());row=meta['rows']; levels=np.array([r[0] for r in row]);S=[];CS=[];CC=[]
for l in range(3):
 zz=[r for r in row if r[0]==l];nr=len(zz);n,rr,z,lv,weight,g=ds[l];j,k=np.triu_indices(n,1);vec=np.array([r[3] for r in zz])/1e5;inds=np.array([r[1] for r in zz]);lbl=np.array([r[2] for r in zz]);A=[]
 for st in range(0,nr,300):
  v=vec[st:st+300];t=rr[inds[st:st+300]];det=v[:,j,0]*v[:,k,1]-v[:,j,1]*v[:,k,0];c=det*z[t];A.extend(np.stack([(c*(lv[t]==m)).sum(1) for m in range(3)],axis=1))
 A=np.array(A);sg=np.sign(A.sum(1));S.extend(A*sg[:,None]);C=np.zeros((nr,7,2,12));
 if l==0:
  xx=(g[lbl]+g[lbl+1])/2;Z=np.concatenate([vec,-vec],axis=1);cross=lambda v,uu: v[:,0]*uu[:,1]-v[:,1]*uu[:,0]
  def val(k,u,v):return (np.maximum(2-abs(u),0) if k==0 else np.maximum(0,1-abs(abs(u)-1)))*(np.sign(v)*np.maximum(0,1-abs(abs(v)-1)))
  def grad(k,x,y):
   u=np.floor(x);v=np.floor(y);a=x-u;b=y-v;f00=val(k,u,v);f10=val(k,u+1,v);f01=val(k,u,v+1);f11=val(k,u+1,v+1);plus=(u+v)%2==0;t=np.where(plus,a>=b,a+b<=1);gx=np.where(t,f10-f00,f11-f01);gy=np.where(np.where(plus,t,~t),f11-f10,f01-f00);return gx,gy
  for i in range(7):
   j=i+7;sx=xx[:,i];sy=xx[:,j];act=(abs(sx)<2)&(abs(sy)<2);u=np.floor(sx);v=np.floor(sy);plus=(u+v)%2==0
   for state in range(2):
    xp=u+(.2 if state==0 else .8);yp=v+np.where(plus,.8 if state==0 else .2,.2 if state==0 else .8)
    for typ in range(2):
     g1,g2=grad(typ,xp,yp);g3,g4=grad(typ,yp,-xp)
     for q in range(1,7):
      vf=Z[:,(i+q)%28]+Z[:,(i-q)%28];vg=Z[:,(j+q)%28]+Z[:,(j-q)%28];valq=g1*cross(Z[:,i],vf)+g2*cross(Z[:,j],vf)+g3*cross(Z[:,j],vg)-g4*cross(Z[:,i],vg);C[:,i,state,6*typ+q-1]=valq*act*sg
 CS.append(C.mean(axis=2).sum(1));CC.append((C[:,:,1]-C[:,:,0])/2)
S=np.array(S);C=np.vstack(CS);K=np.vstack(CC);U=np.column_stack([S,C]);print('row',len(S),'nonzero',np.sum(np.abs(C).sum(1)>0),flush=True);np.savez(w/'dataset.npz',S=S,C=C,K=K,obj=obj)
full=U.copy();b=np.r_[obj,np.zeros(12)];
for it in range(45):
 out=linprog(-b,A_ub=full,b_ub=np.ones(len(full)),bounds=[(.94,1.06)]*3+[(-.007,.007)]*12,method='highs');assert out.success;h=out.x;t=h[3:];d=K@t;v=U@h+abs(d).sum(1);eps=v.max()-1;print(it,-out.fun,eps,'t',np.round(t,5),flush=True)
 if eps<1e-8:break
 j=np.where(v>1+1e-7)[0];j=j[np.argsort(v[j])[-180:]];cc=np.sum(K[j]*np.sign(d[j])[:,:,None],axis=1);full=np.vstack([full,np.column_stack([S[j],C[j]+cc])]);
