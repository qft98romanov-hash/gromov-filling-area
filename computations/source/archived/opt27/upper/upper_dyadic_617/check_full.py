"""Verify a dual rank-two upper bound on the printed 14/28/56 hierarchy with 684 or 740 variables.
Usage: python check_full.py FULL_CERT.json [path/to/weights.py/directory]. No enumeration of untested patterns.
"""
from fractions import Fraction as F
from pathlib import Path
from itertools import combinations
from bisect import bisect_right
import json,sys
R=Path(__file__).resolve().parent

def stream_certificate(path):
 """Rows occupy the final JSON array. Read each witness separately."""
 src=path.open();mark='"rows":[';prefix=''
 while mark not in prefix:
  piece=src.read(65536)
  if not piece:raise ValueError('missing certificate rows')
  prefix+=piece
 head,buf=prefix.split(mark,1);header=json.loads(head.rstrip(',')+'}')
 def entries():
  nonlocal buf
  dec=json.JSONDecoder()
  try:
   while True:
    if len(buf)<32768:buf+=src.read(65536)
    if buf.startswith(']}'):
     if (buf[2:]+src.read()).strip():raise ValueError('trailing certificate text')
     return
    while True:
     try:row,end=dec.raw_decode(buf);break
     except json.JSONDecodeError:
      extra=src.read(65536)
      if not extra:raise
      buf+=extra
    buf=buf[end:];yield row
    if not buf:buf=src.read(65536)
    if buf.startswith(','):buf=buf[1:]
    elif not buf.startswith(']'):raise ValueError('invalid certificate row separator')
  finally:src.close()
 return header,entries()

def check(path,geom):
 sys.path.insert(0,str(geom));from weights import geometric_weights,key
 cert,rows=stream_certificate(path);data=[];prev=None;nv=0
 for n,grid in zip((14,28,56),cert['grids'],strict=True):
  weights=geometric_weights(n,grid)[0];keys=sorted(weights);code={k:i for i,k in enumerate(keys)};ids=[];den=[];newmask=[]
  for k,u,v in keys:
   born=prev is None or min(grid[u],grid[v])< -4*n+16 or max(grid[u+1],grid[v+1])>4*n-16
   if born:ids.append(nv);den.append(1);nv+=1
   elif k%2:ids.append(None);den.append(1)
   else:
    pn,pg,pi,pd,pc=prev;u1=bisect_right([4*x for x in pg],grid[u]+grid[u+1])-1;v1=bisect_right([4*x for x in pg],grid[v]+grid[v+1])-1
    parent=pc[key(pn,k//2,u1,v1,len(pg)-1)];ids.append(pi[parent]);den.append(pd[parent]*2)
  prev=(n,grid,ids,den,code);data.append(prev)
 base_nv=nv
 assert nv in (684,747)
 # An optional exhaustive coordinate witness list avoids using the extension lemma.
 witnesses=R/('unit-support.json' if nv==684 else 'unit-support747.json')
 if witnesses.exists():
  units=json.loads(witnesses.read_text());assert len(units)==nv
  for x,(l,labels,i,j) in enumerate(units):
   n,g,ids,dn,code=data[l];m=len(g)-1
   assert 0<=i<j<n and len(labels)==n and all(0<=s<m for s in labels)
   if l:assert any(g[s+1]<=-4*n+16 or g[s]>=4*n-16 for s in labels)
   for k,t in combinations(range(n),2):
    u,v=labels[k],labels[t];a,b=g[u:u+2];d,e=g[v:v+2];dd=t-k
    assert a-e<8*dd and d-b<8*dd and a+d<8*(n-dd) and -b-e<8*(n-dd)
   w=code[key(n,j-i,labels[i],labels[j],m)];assert ids[w]==x and dn[w]==1
 obj=[F(0) for _ in range(nv)]
 for k,w in weights.items():
  ix=code[k];j=ids[ix]
  if j is not None:obj[j]+=F(w,128*n*n*den[ix])
 cap=cert.get('extra_cap',False)
 if cap:
  assert cap is True
  obj.extend([F(1 if i==0 else -1,112) for i in range(56)]);nv+=56
 resid=[0]*nv;mass=0;tested=set();cell_cache={}
 count=0
 for l,_,labels,vec,y in rows:
  count+=1
  assert l in ([0,1,2,3] if cap else [0,1,2])
  n,g,ids,dn,code=data[min(l,2)];m=len(g)-1; assert type(y) is int and y>=0 and len(vec)==n+(l==3) and len(labels)==n
  if l==3:
   assert labels==[bisect_right(g,4*n-abs(8*i-4))-1 for i in range(n)]
   a,b=vec[-1]
   for j,(c,d) in enumerate(vec[:-1]):resid[base_nv+j]+=4*y*(c*b-d*a)
  assert all(type(a) is int and type(b) is int and a*a+b*b<=10**10 for a,b in vec)
  assert all(type(u) is int and 0<=u<m for u in labels)
  if l:assert any(g[t+1]<=-4*n+16 or g[t]>=4*n-16 for t in labels)
  ck=(min(l,2),tuple(labels))
  if ck not in cell_cache:
   entries=[]
   for i,j in combinations(range(n),2):
    k=j-i;u,v=labels[i],labels[j];lo,hi=g[u:u+2];bo,to=g[v:v+2]
    assert lo-to<8*k and bo-hi<8*k and lo+bo<8*(n-k) and -hi-to<8*(n-k)
    codeix=code[key(n,k,u,v,m)];ix=ids[codeix]
    if ix is not None:
     entries.append((i,j,ix,4//dn[codeix]))
     if dn[codeix]==1:tested.add(ix)
   cell_cache[ck]=entries
  for i,j,ix,factor in cell_cache[ck]:
   a,b=vec[i];c,d=vec[j];resid[ix]+=y*(a*d-b*c)*factor
  mass+=y
 # Any coefficient at its birth level obeys |x_j|<=1. The nonzero rectangular intersection defining its geometric weight admits an open admissible pair. Extend to all 2n points by 1-Lip McShane extension with subsequent antisymmetrization; choose planar rows zero except the designated pair. Birth in an endpoint strip keeps that profile in the tested region. This also covers coefficients absent from positive dual rows.
 balance=[o-F(r,4*10**21) for o,r in zip(obj,resid,strict=True)]
 fixed=cert.get('fixed_p',[]);q=cert.get('fixed_den',1);assert type(q) is int and q>0 and len(fixed)<=base_nv
 assert all(type(t) is int and -q<=t<=q for t in fixed)
 U=F(mass,10**11)+sum(F(t,q)*balance[i] for i,t in enumerate(fixed))+sum(abs(r) for r in balance[len(fixed):]);assert U==F(cert['exact']);print(nv,'variables',count,'phase tests',len(tested),'variables occur at birth in dual support. Finite upper bound:',U,'times pi^2; strict upper using 355/113:',float(U*F(355,113)**2));return U
if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else R/'oriented')
