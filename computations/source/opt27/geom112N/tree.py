"""Conditional SDP witnesses, 56 canonical profiles of the complete 112-direction level."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json,sys,time
import numpy as np
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r.parent.parent/'opt26'/'cap'));from conditional import certify_numerically
q=np.load(r/'data112.npz');rr=q['rr'];free=q['free'];ids=q['ids'];p0=np.load(r/'prepared112-1.npz')['p'];cand=np.load(r/'candidate.npy');p0[free]+=cand
parentpath=Path((r/'parent-path.txt').read_text());parent=json.loads(parentpath.read_text());Q=10**14;P=parent['T'];T=2*P*Q;rnum=round(Q*(1.-1e-8));p=[round(p0[j]*Q*(1.-1e-8))*2*P if g< -1 else (0 if g==-1 else rnum*parent['p'][g]) for j,g in enumerate(ids)];pd=np.array([x/T for x in p]);rho=Fraction(sum(u*int(v) for u,v in zip(p,q['w'])),128*112**2*T);aa,bb=np.triu_indices(112,1);Dscale=10**12
def solve(node):
 case,path,states=node;B=np.zeros((112,112));B[aa,bb]=pd[rr[case]];B-=B.T.copy();val,v,G=certify_numerically(B,states,max_mu=1e-8,stop=.999998)
 if val<.9999995:
  ds=np.ceil((v[:112]+8e-11)*Dscale).astype(np.int64).tolist();ts=np.maximum(0,np.rint(v[112:]*Dscale)).astype(np.int64).tolist();return node,val,{'path':path,'d':ds,'t':ts},None
 w=np.maximum(v[:112],1e-14);dg=np.maximum(G.diagonal().real,1e-10);corr=abs(G)/np.sqrt(dg[:,None]*dg[None,:]);rank=w[aa]*w[bb]/(w[aa]+w[bb])*np.maximum(0,1-corr[aa,bb])**2
 for i,j,k in states:rank[(aa==i)&(bb==j)]=-1
 pos=int(rank.argmax());return node,val,None,(int(aa[pos]),int(bb[pos]))
def main():
 dest=r/'phase-tree';dest.mkdir(exist_ok=True);M=len(rr);z=dict(n=112,grid=q['grid'].tolist(),p=p,rho=str(rho),T=T,band=1,rnum=rnum,parent=parentpath.name,Q=Dscale);(dest/'level112.json').write_text(json.dumps(z,separators=(',',':')))
 print(rho,float(rho)*np.pi**2,flush=True);front=[(c,[],[]) for c in range(M)];trees=[{'splits':[],'leaves':[]} for c in range(M)];start=time.monotonic()
 with ProcessPoolExecutor(2) as pool:
  for dep in range(6):
   if len(front)>2800:print('too many open states',len(front),flush=True);break
   more=[];worst=0;records=0
   for ((case,path,cs),val,leaf,pair) in pool.map(solve,front,chunksize=1):
    worst=max(worst,val)
    if leaf:trees[case]['leaves'].append(leaf)
    else:
     trees[case]['splits'].append({'path':path,'pair':pair});more.extend((case,path+[sec],cs+[(*pair,sec)]) for sec in range(8))
    records+=1
    if records%50==0:print('done',dep,records,'of',len(front),'open children',len(more),'sec',round(time.monotonic()-start),flush=True)
   (dest/'trees.json').write_text(json.dumps(trees,separators=(',',':')));print('depth',dep,'checked',len(front),'next',len(more),'worst parent',worst,'sec',round(time.monotonic()-start),flush=True);front=more
   if not front:print('COMPLETE',flush=True);return
 print('unresolved',len(front),flush=True)
if __name__=='__main__':main()
