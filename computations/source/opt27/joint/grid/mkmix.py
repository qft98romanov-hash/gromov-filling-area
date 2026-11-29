from pathlib import Path
r=Path(__file__).resolve().parent
s=(r/'coarsefit.py').read_text().replace('for it in range(',"from scipy.optimize import minimize_scalar\nprevU=[];prevD=[]\nfor it in range(")
s=s.replace('mx=0;diag_count=0','mx=0;diag_count=0;curU=[];curD=[]').replace('  mx=max(mx,vals.max())','  if full:curU.append(vals);curD.append(d.dn)\n  mx=max(mx,vals.max())');a=s.index(' if full and val>best:');b=s.index(' cc=np.vstack',a)
s=s[:a]+''' if full:
  if not prevU:
   prevU=[q/mx for q in curU];prevD=[d.copy() for d in curD];best=val;bestx=x/mx
   np.savez(raw/(tag+'-best.npz'),x=bestx,area=best,**{f'd{d.level}':p for d,p in zip(ds,prevD)})
  else:
   uu=np.concatenate(prevU);vv=np.concatenate(curU);o1=obj@x;dv=vv-uu
   def merit(t):return -(best+(o1-best)*t)/np.max(uu+t*dv)
   res=minimize_scalar(merit,bounds=(0,1),method='bounded', options={'xatol':1e-9});t=max([0.,res.x,1.],key=lambda x:-merit(x));new=-merit(t)
   if new>best+1e-12:
    norm=np.max(uu+t*dv);bestx=((1-t)*bestx+t*x)/norm;best=new
    for l in range(3):
     aa=(1-t)*prevU[l];bb=t*curU[l];cc=aa+bb;prevD[l]=(aa[:,None]*prevD[l]+bb[:,None]*curD[l])/cc[:,None];prevU[l]=cc/norm
    np.savez(raw/(tag+'-best.npz'),x=bestx,area=best,**{f'd{d.level}':p for d,p in zip(ds,prevD)});print('mixture',round(t,5),round(best,9),flush=True)
''' +s[b:];s=s.replace('maxopt=360 if full else 140','maxopt=700 if full else 140');s=s.replace('q[-700:]','q[-1100:]').replace('q[:-700],min(max(0,len(q)-700),320)','q[:-1100],min(max(0,len(q)-1100),500)');s=s.replace('.25 if (it+1)%freq==0 else .7','.65 if (it+1)%freq==0 else .7').replace('.75 if (it+1)%freq==0 else .3','.35 if (it+1)%freq==0 else .3');
for z in [r,r.parent/'outer']:(z/'mixfit.py').write_text(s)
