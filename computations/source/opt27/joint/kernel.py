from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;bulk=here.parent/'bulk';nv=684;outputs={}
for i in range(3):
 f=np.load(bulk/f'real{i}.npz');n=int(f['n']);grid=f['grid']/8;h=np.pi/n
 for j in np.flatnonzero(f['den']==1):
  k,m,l=f['keys'][j];idx=f['ids'][j];ang=h*k;a,b=grid[m:m+2];c,d=grid[l:l+2];t=(np.arange(20)+.5)/20;xx,yy=np.meshgrid(a+(b-a)*t,c+(d-c)*t);valid=(abs(xx-yy)<=k)&(abs(xx+yy)<=n-k);x,y=xx[valid],yy[valid];assert len(x)
  u=np.sin(h*x);v=np.sin(h*y);s=np.sin(ang);co=np.cos(ang);D=(1-u*u)*(1-v*v);num=1-u*u-((v-u*co)/s)**2;norm=h*h/np.pi
  for ep in [0,.02,.07]:
   p=np.maximum(0,num/(D+ep));p=np.minimum(35,p)
   for power in [.5,1,1.5,2]:
    key=f'p{ep}-{power}';outputs.setdefault(key,np.zeros(nv))[idx]=norm*(p**power).mean()
  for power in [.5,1,1.5]:
   for ep in [.05,.2]:
    key=f'v{ep}-{power}';outputs.setdefault(key,np.zeros(nv))[idx]=norm*np.mean(s/(D**power+ep))
  for k2 in [1,3,5]:
   key=f'm{k2}';outputs.setdefault(key,np.zeros(nv))[idx]=norm*np.sin(k2*ang)*np.mean(np.sqrt(D))
np.savez(here/'high'/'kernels.npz',**outputs)
