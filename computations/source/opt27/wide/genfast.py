from pathlib import Path
s=Path('allqp.py').read_text().replace('for it in range(int(os.getenv',"basen=None;bdn=None;rad=.0005\nfor it in range(int(os.getenv").replace('saved=[]; mx=0;','saved=[]; norms=[]; mx=0;').replace('saved.append(rows)','saved.append(rows);norms.append(scores)')
a=s.index(' val=obj@x;score=val/mx');b=s.index(" print(it,'best",a)
s=s[:a]+''' val=obj@x;score=val/mx
 if basen is None: basen=[u.copy() for u in norms];bdn=[t.copy() for t in saved];bx=x.copy()
 opt=-1;bt=1;bn=mx
 for t in [0.,.005,.012,.025,.05,.12,.25,.4,.65,.85,1.]:
  norm=max(((1-t)*a+t*b).max() for a,b in zip(basen,norms)); vv=(obj@bx*(1-t)+val*t)/norm
  if vv>opt:opt=vv;bt=t;bn=norm
 if opt>best+1e-12:
  t=bt;nu=[((1-t)*a+t*b)/bn for a,b in zip(basen,norms)];dd=[((1-t)*a[:,None]*ad+t*b[:,None]*td)/(bn*u[:,None]) for a,b,ad,td,u in zip(basen,norms,bdn,saved,nu)]
  best=opt;bestx=((1-t)*bx+t*x)/bn;out=dict(x=bestx,area=best,worst=bn)
  for d,dd1 in zip(dlist,dd):out[f'd{d.level}']=dd1
  bx=bestx.copy();bdn=dd;basen=nu;tmp=here/(os.getenv('OUT','candidate')+'.tmp.npz');np.savez(tmp,**out);tmp.replace(here/(os.getenv('OUT','candidate')+'.npz'))
''' +s[b:]
a=s.index(" st=clarabel.DefaultSolver(P,q,coeff");s=s[:a]+''' full=vstack([coeff,eye(nv),-eye(nv)],format='csc');bb=np.r_[np.ones(coeff.shape[0]),bestx+rad,-bestx+rad]
 st=clarabel.DefaultSolver(P,q,full,bb,[clarabel.NonnegativeConeT(len(bb))],params)
 sol=st.solve();v=np.asarray(sol.x);x=bestx+(v-bestx)*[.9,.4,.75,.27,1.][it%5]
 if it%6==5:
  z=np.array(sol.z[:coeff.shape[0]]);sl=1.-coeff@bestx;use=np.flatnonzero((z>1e-8)|(sl<1e-4));cuts=[coeff[use].tocsr()]
 if it in (15,32,55,77):rad=min(.005,rad*1.8);pen*=.7
''';Path('allfast.py').write_text(s)
