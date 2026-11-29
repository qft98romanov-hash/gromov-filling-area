import math, numpy as np
from pathlib import Path
from collections import defaultdict

def samples(d, dset,work):
 n=d.n;h=math.pi/n;NTheta=24;NLat=450;g=d.grid;cache={};lookup={row.tobytes():i for i,row in enumerate(d.labels)};perm=[((r+s*np.arange(n))%(2*n),s) for s in [1,-1] for r in range(2*n)]
 maxlat=math.pi/2 if n==14 else 2*h
 full=[];seen=defaultdict(int); rng=np.random.default_rng(794)
 for q in range(NLat):
  for k in range(NTheta):
   lat=maxlat*(q+rng.uniform(.08,.92))/NLat;theta=h*(k+rng.uniform(.08,.92))/(2*NTheta);sl,cl=math.sin(lat),math.cos(lat)
   # Higher levels inherit unless all finer anchor endpoint strips are inactive.
   block=False
   for d2 in dset[d.l+1:]:
    hh=math.pi/d2.n;disttheta=abs((theta+hh/2)%hh-hh/2)
    if cl*math.cos(disttheta)>math.cos(2*hh):block=True;break
   if block:continue
   if n>14 and cl*math.cos(theta)<math.cos(2*h):continue
   ang=theta-h*np.arange(n);u=cl*np.cos(ang);labs=np.searchsorted(g,8*np.arcsin(u)/h,side='right')-1; labs=np.asarray(labs,np.uint8);kk=labs.tobytes()
   if kk not in cache:
    best=b'\xff'*n;tab=np.r_[labs,len(g)-2-labs]
    for ix,s in perm:
     ls=tab[ix].tobytes()
     if ls<best:best=ls;back=ix;flip=s
    cache[kk]=(lookup[best],back,flip)
   ix,pp,s=cache[kk];seen[ix]+=1
   # Preserve many angular tests in the broadest cells and one in every thin cell.
   if seen[ix]>22 and rng.random()>.04:continue
   norm=np.sqrt(1-u*u);w=np.stack((-np.sin(ang)/norm,-sl*np.cos(ang)/norm),axis=1);w=w[pp%n].copy();w[pp>=n]*=-1
   if s==-1:w[:,1]*=-1
   wi=np.trunc(100000*w).astype('int32'); assert np.max(np.sum(wi.astype('int64')**2,axis=1))<=10**10
   full.append((ix,wi))
 return np.array([i for i,w in full],int),np.array([w for i,w in full],np.int32)
