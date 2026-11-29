from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'faster.py').read_text().replace('for it in range(int(os.getenv(\'NITER\',\'100\'))):','''for d in dlist:
 diagnosis=np.load(here/f'diag{d.level}.npz');d.relax=diagnosis['id'][(diagnosis['sdp']>.9972)&((diagnosis['sdp']-diagnosis['disk'])>.0006)]
 d.rpat=np.ascontiguousarray(d.rr[d.relax]);d.init=np.zeros((len(d.relax),d.n,2));d.rex=set(d.relax)
print('relaxed',[(d.n,len(d.relax)) for d in dlist],flush=True)
for it in range(int(os.getenv('NITER','100'))):''')
s=s.replace('inds=np.flatnonzero(score>target)','inds=np.setdiff1d(np.flatnonzero(score>target),d.relax)')
s=s.replace('  # Refresh diagonal estimates','''  if len(d.relax):
   rr=d.relax;a=np.zeros((len(rr),d.n,2),dtype='int32')
   if it==0:
    sub=H[rr].copy();sub[:,d.dg,d.dg]=d.dn[rr];_,U=np.linalg.eigh(sub);d.init=np.ascontiguousarray(U[:,:,0]).view('float64').reshape(len(rr),d.n,2)
   lib(len(rr),d.n,ip(d.rpat),ip(w0),ip(d.init),12,100,it+6768941,ip(a));d.init=a.astype(float);xx=d.init[:,:,0]/1e5;yy=d.init[:,:,1]/1e5;dc=xx[:,d.j]*yy[:,d.k]-yy[:,d.j]*xx[:,d.k];A=convert(d,rr,dc);lower=A@x;scores[rr]=lower+2.5e-5;sel=(lower>(.992 if it==0 else .99987));add(A[sel])
  # Refresh diagonal estimates''')
s=s.replace('nv=312; dlist=[]', '''nv=312; dlist=[]
import ctypes
lib=ctypes.CDLL(str(root/'angles.so')).angles;ip=lambda a:a.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p]''')
# Keep promising active inequalities, enough to stabilize the proximal iterate.
s=s.replace('use=np.nonzero(np.asarray(sol.z)>1.e-7)[0]', 'use=np.union1d(np.flatnonzero(np.asarray(sol.z)>1.e-7),np.argsort(coeff@bestx)[-600:])')
(p/'hybrid.py').write_text(s)
