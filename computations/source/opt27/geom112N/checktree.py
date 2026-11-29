"""Regenerate full-grid cells and verify torus coverage and every conditional PSD leaf."""
from pathlib import Path
from fractions import Fraction
from itertools import combinations
import ctypes,sys,json
import numpy as np
r=Path(__file__).resolve().parent
try:
 from geom import levels
except ImportError:
 sys.path.insert(0,str(r.parent.parent/'opt26'/'fuse'/'oriented'));from geom import levels
DIRECTIONS=[(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)]
def check(parentfile,directory,partial=False):
 parent=json.loads(Path(parentfile).read_text());directory=Path(directory);z=json.loads((directory/'level112.json').read_text());trees=json.loads((directory/'trees.json').read_text());n=z['n'];T=z['T'];Q=z['Q'];assert n==2*parent['n']==112 and z['band']==1 and z['parent']==Path(parentfile).name
 wt,pats,inh,free=levels(parent,n,z['grid'],z['band']);assert len(pats)==len(trees)==56 and len(free)==111;P=z['p'];assert len(wt)==len(P) and all(type(x) is int for x in P)
 assert 0<=2*parent['T']*z['rnum']<=T
 for i,j in inh:assert P[i]==(0 if j is None else z['rnum']*parent['p'][j])
 rho=Fraction(sum(w*p for w,p in zip(wt,P)),128*n*n*T);assert rho==Fraction(z['rho'])
 lib=ctypes.CDLL(str(r/'general.so')).verify_general;lib.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p];lib.restype=ctypes.c_int
 assert Q==10**12;sc=10**3;S=Q*sc;assert 1414**2<2*1000**2 and 4*923**2<3414*1000 and 2*1306**2<3414*1000
 pp=[v*S//T for v in P];iu=np.triu_indices(n,1);nc=0;missing=0
 for i,(tab,pat) in enumerate(zip(trees,pats,strict=True)):
  su={tuple(s['path']):tuple(s['pair']) for s in tab['splits']};ls={tuple(s['path']):s for s in tab['leaves']};assert len(su)==len(tab['splits']) and len(ls)==len(tab['leaves'])
  baseim=np.zeros((n,n),np.int64);baseim[iu]=[pp[c] for c in pat];seen=set()
  def visit(path,cs):
   nonlocal nc,missing
   if path not in su and path not in ls:
    missing+=1;assert partial;return
   assert path not in seen;seen.add(path)
   if path in su:
    assert path not in ls;u,v=su[path];assert 0<=u<v<n
    for k in range(8):visit(path+(k,),cs+[(u,v,k)])
    return
   d=ls[path]['d'];tau=ls[path]['t'];assert len(d)==n and len(tau)==len(cs) and all(type(v) is int and v>=0 for v in d+tau)
   budget=1000*sum(d);im=baseim.copy();re=np.zeros((n,n),np.int64);np.fill_diagonal(re,[2*sc*v-n for v in d])
   for (j,k,sec),u in zip(cs,tau):
    a,b=DIRECTIONS[sec];re[j,k]-=sc*u*a;im[j,k]-=sc*u*b;budget-=u*(1306 if a and b else 923)
   # 2 S H differs in each upper entry by an imaginary remainder in [0,1).
   # Removing n from the diagonal dominates all these errors.
   assert budget<=1000*Q and lib(n,re.ctypes.data,im.ctypes.data)==1,(i,path);nc+=1
  visit((),[]);assert seen==set(su)|set(ls)
 print('proof cases',len(pats),'checked leaves',nc,'missing subtrees',missing,'rho',rho,flush=True)
if __name__=='__main__':check(sys.argv[1],sys.argv[2],len(sys.argv)>3 and sys.argv[3]=='--partial')
