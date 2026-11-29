from pathlib import Path
s=Path('splitfit.py').read_text().replace("f'fine{l}.npz'","f'{sys.argv[3]}{l}.npz'");a=s.index('def assess(');b=s.index('pen=float',a)
s=s[:a]+'''def assess(d,x,full,it):
 xx=np.r_[x,0][d.ids]*d.mult; rows=np.arange(d.m) if full else d.active
 norms=np.concatenate([norm(d,xx,c) for c in np.array_split(rows,1+len(rows)//320)]); ix=np.flatnonzero(norms>(.9984 if it==0 else .99972));
 if len(ix)>220:
  order=ix[np.argsort(norms[ix])];ix=np.r_[order[-155:],rng.choice(order[:-155],min(65,len(order)-155),replace=False)]
 cuts=[]; expensive=[]
 def append(rs,pr,th):
  pat=d.rr[rs];arr=np.zeros((len(rs),nv+1));np.add.at(arr,(np.arange(len(rs))[:,None],d.ids[pat]),pr*d.mult[pat]);cc=arr[:,:-1];cost=cc@x;take=cost>th
  if take.any():cuts.append(cc[take]);
  return cost
 for js in np.array_split(ix,1+len(ix)//110):
  if not len(js):continue
  rs=rows[js];H=matrices(d,xx,rs);iv=1/np.sqrt(d.d[rs]);v,V=np.linalg.eigh(H*iv[:,None,:]*iv[:,:,None]);u=V[:,:,0];u/=np.maximum(abs(u),1.e-12);pr=(u[:,d.j].conj()*u[:,d.k]).imag;cs=append(rs,pr,.9985 if it<2 else .99975);expensive.extend(js[cs<np.minimum(.99990,norms[js]-.00012)].tolist())
 if full:
  # Every row that can prevent a meaningful new feasible score, including those missed by active-set cuts.
  act=float(obj@x);desired=max(1.00002,act/max(best+.00018,.1));nwant=1.0003 if it<1 else min(desired,1.0010)
  need=np.flatnonzero(norms>nwant)
  if len(need)>3000:need=need[np.argsort(norms[need])[-3000:]]
  extra=np.argsort(norms)[-110:];expensive=np.unique(np.r_[need,extra,np.asarray(expensive,dtype=int)])
 else:
  expensive=np.asarray(expensive,dtype=int);
  if len(expensive)>32:expensive=expensive[np.argsort(norms[expensive])[-32:]]
 for js in np.array_split(expensive,1+len(expensive)//70):
  if not len(js):continue
  rs=rows[js];H=matrices(d,xx,rs);ds,pr=optimal(d,H,d.d[rs]*norms[js,None]);ns=ds.sum(1);update=ns<norms[js];d.d[rs[update]]=ds[update]/ns[update,None];norms[js[update]]=ns[update];append(rs,pr,.9987 if it<2 else .9998)
 if full:
  ids=np.flatnonzero(norms>.9978);pos=ids[np.argsort(norms[ids])];high=pos[-580:];rs=pos[:-580];sample=rng.choice(rs,min(480,len(rs)),replace=False);d.active=np.unique(np.r_[high,sample,rows[ix]]).astype(int)
 return norms.max(),cuts
''' + s[b:];s=s.replace('for it in range(125):','for it in range(140):').replace('full=it%11==0','full=it%9==0').replace('value=obj@x/worst;best_score=0.;proposal=None',"value=obj@x/worst;best_score=0.;proposal=None;np.savez(r/(tag+'-trial.npz'),x=x.copy(),area=value,**{f'd{d.l}':d.d for d in D})");s=s.replace('radius=.0006 if it<20 else .0014 if it<42 else .0028','radius=.0012 if it<18 else .0021 if it<40 else .0032');Path('quickfit.py').write_text(s)
