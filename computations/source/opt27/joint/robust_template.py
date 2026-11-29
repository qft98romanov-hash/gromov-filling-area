from pathlib import Path
p=Path(__file__).resolve().parent
for file,name in [('faster.py','robust.py'),('cap2.py','robustcap.py')]:
 s=(p/file).read_text().replace('from scipy.sparse import vstack,diags,csc_matrix,eye','from scipy.sparse import vstack,diags,csc_matrix,eye,save_npz,load_npz')
 s=s.replace("for it in range(int(os.getenv('NITER','100'))):",'''identity=eye(nv,format='csr')
 if_doesnt_apply=0
for it in range(int(os.getenv('NITER','100'))):'''.replace(' if_doesnt_apply=0\n',''))
 s=s.replace("coeff=vstack(cuts,format='csc');P=diags(pen,format='csc');q=-obj-pen*bestx", """coeff=vstack(cuts,format='csc');P=diags(pen,format='csc');q=-obj-pen*bestx
 radius=.0013+.016*np.abs(bestx);allmat=vstack([coeff,identity,-identity],format='csc');rhs=np.r_[np.ones(coeff.shape[0]),bestx+radius,-bestx+radius]""")
 s=s.replace("st=clarabel.DefaultSolver(P,q,coeff,np.ones(coeff.shape[0]),[clarabel.NonnegativeConeT(coeff.shape[0])],params)","st=clarabel.DefaultSolver(P,q,allmat,rhs,[clarabel.NonnegativeConeT(len(rhs))],params)")
 s=s.replace("use=np.nonzero(np.asarray(sol.z)>1.e-7)[0];cuts=[coeff[use].tocsr()]", """zz=np.asarray(sol.z)[:coeff.shape[0]];importance=np.maximum(coeff@bestx,coeff@v);use=np.union1d(np.flatnonzero(zz>1e-7),np.argsort(importance)[-1800:]);cuts=[coeff[use].tocsr()]
  save_npz(here/(os.getenv('OUT','candidate')+'-cuts.npz'),cuts[0])""")
 s=s.replace('identity=eye(nv,format=',"if os.getenv('CUTS'):\n cuts.append(load_npz(os.getenv('CUTS')))\nidentity=eye(nv,format=")
 (p/name).write_text(s)
