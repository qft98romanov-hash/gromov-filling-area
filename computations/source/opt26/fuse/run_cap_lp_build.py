from pathlib import Path
p=Path('dual4.py').read_text().replace('nv=312','nv=368').replace("6.0632/np.pi**2","6.0645/np.pi**2").replace("best<6.0633","best<6.06455")
ip=p.index("print('base'")
p=p[:ip]+'''
from bisect import bisect_right
sys.path.insert(0,str(root/'oriented'))
from weights import key,geometric_weights
grid=json.loads((root/'oriented/joint_fixed-L2.json').read_text())['grid']
keys=sorted(geometric_weights(56,grid)[0]); indexkey={k:i for i,k in enumerate(keys)}
labs=[bisect_right(grid,4*56-abs(8*i-4))-1 for i in range(56)]
n=57
pairwise=np.array([indexkey[key(56,j-i,labs[i],labs[j],len(grid)-1)] if j<56 else len(keys)+i for i,j in combinations(range(n),2)])
dc=SimpleNamespace(n=n,level=3,m=1)
dc.j,dc.k=np.triu_indices(n,1);dc.rr=pairwise[None,:].astype('int16')
dc.ids=np.r_[dlist[2].ids[:-1],np.arange(312,nv),nv]
dc.mul=np.r_[dlist[2].mul,4*np.ones(56,dtype='int64')]
dc.muls=dc.mul[dc.rr];dc.jids=dc.ids[dc.rr];dc.jids[dc.jids<0]=nv
dc.active=np.arange(1)
dc.diag=np.ones((1,n))/n
sg=np.ones(56,dtype='int64');sg[0]=-1
O[312:nv]=-(4*128*56**2//112)*sg
obj=O[:-1]/(4*128*56**2)
cc=np.array(json.loads((root/'caps/joint_fixed_cap.json').read_text())['c'])/1e12
x0[312:nv]=-cc
''' +p[ip:]
p=p.replace("load_cert(root/'dual3_bound.json')","load_cert(root/'dual5_bound.json')").replace("root/'dual4_bound.json').write_text","root/'capLP_bound.json').write_text").replace("if it>0 and it%7==0 and (root/'dual3_bound.json').exists():load_cert(root/'dual3_bound.json')","if it>0 and it%9==0:load_cert(root/'dual5_bound.json')")
p=p.replace('local=(.0018+.1*abs(x0[:-1]))','local=(.0018+.1*abs(x0[:-1]));local[312:]=.003')
i=p.index(' if it>0 and it%7==0')
p=p[:i]+''' # Test the augmented local row at the proposed coefficients, and nearby cap vectors.
 d=dc;curr=cand[d.ids[:-1]%(nv+1)]*d.mul/4;ai=np.array([0])
 rng=np.random.default_rng(889645+it)
 rr=int(len(curr)-56)
 def cap_record(vv):
  xx=vv[:,0].astype('int64');zz=vv[:,1].astype('int64')
  ab=(xx[d.j]*zz[d.k]-zz[d.j]*xx[d.k])*d.muls[0]
  aa=np.zeros(nv+1,dtype='int64');np.add.at(aa,d.jids[0],ab)
  return aa[:-1]
 aas=[];rrs=[]
 def capcut(vv):
  assert np.max((vv.astype('int64')**2).sum(1))<=10**10
  aas.append(cap_record(vv));rrs.append((3,0,vv.tolist()))
 if it==0:
  # Necessary cut on the cap objective alone.
  vv=np.zeros((57,2),dtype='int32');vv[:-1,0]=-100000*sg;vv[-1,1]=100000;capcut(vv)
  Q=np.zeros((56,56));J,K=np.triu_indices(56,1);Q[J,K]=curr[pairwise[dc.k<56]];Q-=Q.T.copy()
  y=np.sign((-sg)@Q)
  for kk in range(1,50):
   a=kk*np.pi/100
   vv[:-1,0]=(-1e5*np.cos(a)*sg).astype('int32');vv[:-1,1]=(1e5*np.sin(a)*y).astype('int32');capcut(vv)
 for k in range(28):
  w=curr.copy()
  if k:w[rr:]+=rng.normal(0,10**rng.uniform(-4,-1.5),56)
  aa,vv=getcuts(d,w,ai,8,105843+it*30+k)
  xy=vv[0]
  # Besides new phase and its opposite, allow angle differences of last coordinate.
  for phi in (0,np.pi/2,np.pi,-np.pi/2):
   t=np.arctan2(xy[-1,1],xy[-1,0])+phi
   zz=xy.copy();zz[-1]=[int(1e5*np.cos(t)),int(1e5*np.sin(t))]
   capcut(zz)
 add(aas,rrs)
''' +p[i:]
p=p.replace("it%7==0 and (root/'dual3_bound.json').exists():load_cert(root/'dual5_bound.json')","it%9==0:load_cert(root/'dual5_bound.json')")
Path('capLP.py').write_text(p)
