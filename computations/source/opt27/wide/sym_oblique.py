"""Optimize symmetric oblique displacements on an entire n=14 cell."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import linprog,minimize_scalar
P=Path(__file__).resolve().parent;doc=json.loads((P/'oblique-local.json').read_text());n=14;I=np.eye(n);Y=np.r_[I,-I];G=Y[1:n+1]-Y[:n];ind=np.arange(n);j,k=np.triu_indices(n,1);T=doc['scale'];d=np.array(doc['diagonal'])/T;w=np.zeros((n,n));w[j,k]=np.array(doc['weights'])/T;w-=w.T.copy();ir=1/np.sqrt(d);H=.5j*w*ir[:,None]*ir[None,:];e,v=np.linalg.eigh(H);point=v[:,0]*ir;co=[];BB=[]
for r in range(1,8):
 L=(Y[(ind+r)%(2*n)]-Y[(ind+n+1-r)%(2*n)])*.5
 B=np.einsum('ij,ik->ijk',G,L);B=B-B.swapaxes(1,2);co.append(np.array([-np.real(point.conj()@(.5j*b)@point) for b in B]));BB.append(B)
co=np.array(co);BB=np.stack(BB);A=((np.arange(1<<n)[:,None]>>ind)&1);A=A[A[:,11:].sum(1)<=1];B=(A-.5)@co.T;z=linprog([0]*7+[1],A_ub=np.c_[B,-np.ones(len(B))],b_ub=np.zeros(len(B)),bounds=[(-1,1)]*7+[(None,None)],method='highs');print('coarse all assigned',z.fun,z.x,flush=True)
# Open rational inequalities. The upper and lower changes consist of sums of
# at most 2n endpoint values with denominator eight. Keeping a margin of
# 1/8000 per elementary strict inequality preserves feasibility on this grid.
a=np.array(doc['cell']);gg=np.array(doc['bin_ticks'])*1000;lo=np.r_[gg[a]+1,-gg[a+1][0]+1];hi=np.r_[gg[a+1]-1,-gg[a][0]-1];names=set();visited=0
for step in [1]:
 def dfs(i,start_low,start_high,low_sum,high_sum,fixed_low,fixed_high,bits):
  global visited
  visited+=1
  if i==n:
   if max(2*start_low,-high_sum,-2*fixed_high)<=min(2*start_high,-low_sum,-2*fixed_low):names.add(bits)
   return
  for a,b,sg in [(-7999,-4001,0),(-3999,3999,1),(4001,7999,0)]:
   sa=low_sum+a;sb=high_sum+b;ll=max(fixed_low+a,int(lo[i+1]));hh=min(fixed_high+b,int(hi[i+1]));s0=max(start_low,ll-sb);s1=min(start_high,hh-sa)
   if ll<=hh and s0<=s1:dfs(i+1,s0,s1,sa,sb,ll,hh,bits|(sg<<i))
 dfs(0,int(lo[0]),int(hi[0]),0,0,int(lo[0]),int(hi[0]),0)
A=((np.array(sorted(names))[:,None]>>ind)&1);B=(A-.5)@co.T;z=linprog([0]*7+[1],A_ub=np.c_[B,-np.ones(len(B))],b_ub=np.zeros(len(B)),bounds=[(-1,1)]*7+[(None,None)],method='highs');print('visited',visited,'patterns',len(A),'symmetric derivative',z.fun,z.x,flush=True)
if z.fun< -1e-8:
 coeff=z.x[:7];edge=np.einsum('r,rijk->ijk',coeff,BB);M=np.einsum('ai,ijk->ajk',A-.5,edge)*ir[None,:,None]*ir[None,None,:]*.5j
 def ev(t):return (-np.linalg.eigvalsh(H[None,:,:]+t*M)[:,0]).max()
 opt=minimize_scalar(ev,method='bounded',bounds=(0,.0006),options={'xatol':1e-13});print('sym optimum',opt.x,opt.fun,'before',ev(0),flush=True)
