from pathlib import Path
p=Path(__file__).parent; s=(p/'train.py').read_text()
s=s.replace('loadseed(); best=0;bestx=x.copy(); allcuts=[];ncut=0', '''seed=np.load(sys.argv[1]);x=seed['x'].copy();
for d in D:d.d=seed[f'd{d.l}'];d.d/=d.d.sum(1)[:,None]
best=0;bestx=x.copy(); allcuts=[];ncut=0;best_score=0.;proposal=None;tag=sys.argv[2]''').replace("np.savez(r/'best.npz'","np.savez(r/(tag+'-best.npz')")
s=s.replace('full=it%10==0;worst=0;new=[]', '''full=it%11==0
 if full and it and proposal is not None:x=proposal.copy()
 worst=0;new=[]''')
s=s.replace('if len(ix)>230:', 'if len(ix)>115:').replace('order[-125:],rng.choice(order[:-125],min(len(order)-125,105)','order[-70:],rng.choice(order[:-70],min(len(order)-70,45)')
s=s.replace('if full:\n  value=obj@x/worst','''if not full and obj@x/worst>best_score:
  best_score=obj@x/worst;proposal=x.copy()
 if full:
  value=obj@x/worst;best_score=0.;proposal=None''')
s=s.replace("if it%10==7 and len(allcuts)>3:","if it%28==25 and len(allcuts)>3:").replace('slack<.0001','slack<.002').replace('pen*=.7','pen*=.75')
s=s.replace("A,np.ones(A.shape[0]),[clarabel.NonnegativeConeT(A.shape[0])],par)","AB,bb,[clarabel.NonnegativeConeT(len(bb))],par)")
s=s.replace('q=-obj-pen*bestx;solver=', '''q=-obj-pen*bestx
 radius=.0006 if it<15 else .0013
 AB=sparse.vstack([A,sparse.eye(nv),-sparse.eye(nv)],format='csc');bb=np.r_[np.ones(A.shape[0]),bestx+radius,radius-bestx]
 solver=''')
(p/'fast.py').write_text(s)
