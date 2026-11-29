from pathlib import Path
base=Path(__file__).resolve().parent
for file,name in [('faster.py','mix.py'),('cap2.py','mixcap.py')]:
 s=(base/file).read_text().replace('for it in range(int(os.getenv(\'NITER\',\'100\'))):','''from scipy.optimize import linprog
pool_x=[];pool_d=[];pool_u=[];bests=[]
for it in range(int(os.getenv('NITER','100'))):''').replace('saved.append(rows)','saved.append(scores[:,None]*rows)');ia=s.index(' if score>best+1e-12:');ib=s.index(' print(it,',ia)
 v=''' # Optimize convex combinations using the independent trace budget of every pattern.
 pool_x.append(x.copy());pool_u.append(np.concatenate([mat.sum(1) for mat in saved]));pool_d.append([mat.astype(np.float32) for mat in saved]);bests.append(val)
 wmix=np.zeros(len(pool_x));wmix[-1]=1/mx
 if it>0:
  U=np.asarray(pool_u);relevant=U.max(0)>.988
  lp=linprog(-np.array(bests),A_ub=U[:,relevant].T,b_ub=np.ones(np.count_nonzero(relevant)),bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
  if lp.success:
   lm=np.maximum(0,lp.x);wv=lm/np.max(lm@U)
   if wv@bests>score:wmix=wv;score=wv@bests
 if score>best+1e-12:
  best=score;bestx=wmix@np.array(pool_x);out=dict(x=bestx,area=best,worst=1.)
  active_contributors=np.where(wmix>0)[0]
  for di,d in enumerate(dlist):
   ds=sum(wmix[q]*pool_d[q][di].astype(float) for q in active_contributors);ds/=ds.sum(1)[:,None];out[f'd{d.level}']=ds
  np.savez(here/(os.getenv('OUT','candidate')+'.npz'),**out)
 if len(pool_x)>45:
  keep=[i for i in range(len(pool_x)) if wmix[i]>1e-8 or i>=len(pool_x)-16];pool_x=[pool_x[i] for i in keep];pool_u=[pool_u[i] for i in keep];pool_d=[pool_d[i] for i in keep];bests=[bests[i] for i in keep]
''';s=s[:ia]+v+s[ib:];(base/name).write_text(s)
