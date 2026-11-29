from pathlib import Path
import ctypes,json,sys,time
from fractions import Fraction as Q
import numpy as np
from scipy import sparse
from types import SimpleNamespace
from fast_lp import solve
begin=time.monotonic();p=Path(__file__).resolve().parent;root=p.parent.parent;b=p.parent/'bulk';pref=sys.argv[1];base=Path(sys.argv[2]);T=10**14;Y=10**11;scale=4*10**10;N=747 if pref=='fine' else 684;F=N-162;P=np.zeros(N+1,np.int64);grids=[]
for l in range(3):
 s=np.load(b/f'{pref}{l}.npz');cap=json.loads((base/f'bulk-L{l}.json').read_text());ids=s['ids'];dn=s['den'];g=s['grid'];assert list(g)==cap['grid'] and T%cap['T']==0
 born=(ids>=0)&(dn==1);P[ids[born]]=np.array(cap['p'],dtype='int64')[born]*(T//cap['T']);grids.append(g.tolist())
n=56;slots=s['rr'];labels=np.fromfile(b/f'{pref}2.bin','uint8').reshape(-1,n);M=len(slots);ids[ids<0]=N;mul=np.where(dn>0,4//np.maximum(dn,1),0);O=np.zeros(N+1,dtype='int64');np.add.at(O,ids,s['weight']*mul);den=4*128*56**2;obj=O[:-1]/den;bar=P/T;I,J=np.triu_indices(n,1);ini=np.load(p/'phase_cache2.npz')['z'];rng=np.random.default_rng(505)
cs=ctypes.CDLL(str(p/'separate.so')).scanscores;ang=ctypes.CDLL(str(root/'opt26/fuse/angles.so')).angles;ptr=lambda q:q.ctypes.data_as(ctypes.c_void_p);cs.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*4;ang.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*3+[ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p]
A=[];raw=[];seen=set()
def add(i,z):
 z=np.asarray(z,'int32');kk=(i,z.tobytes())
 if kk in seen:return
 seen.add(kk);a,h=z.astype('int64').T;r=slots[i];det=(a[I]*h[J]-a[J]*h[I])*mul[r];v=np.zeros(N+1,'int64');np.add.at(v,ids[r],det);A.append(v[:-1]);raw.append((i,z))
from check_full import stream_certificate
fil=p/('fine747-upper.json' if pref=='fine' else 'scan684-upper.json');own=p/f'{pref}-fixedtail-upper.json';fil=own if own.exists() else fil;_,ent=stream_certificate(fil)
for l,i,lab,z,y in ent:
 if l==2 and y>=50:add(i,z)
for i in rng.choice(M,440,replace=False):add(int(i),ini[i])
print('start',len(raw),'full area',obj@bar[:-1]*np.pi**2,flush=True);best=10.;path=p/f'{pref}-fixedtail-upper.json'
for it in range(160):
 ar=np.asarray(A);slack=np.maximum(1e-7,1-ar@bar[:-1]/scale);aa=sparse.csr_matrix((2/scale)*ar[:,F:]/slack[:,None]);job=solve(aa,2*obj[F:],iterations=50);yy=np.maximum(0,np.round(job.y[:len(raw)]*Y/slack)).astype('int64');keep=np.flatnonzero(yy);rem=np.array(O[:-1],dtype=object)*scale*Y
 for k in keep:rem-=int(yy[k])*A[k].astype(object)*den
 u=Q(sum(int(yy[k]) for k in keep),Y)+(Q(sum(int(P[i])*int(rem[i]) for i in range(F)),T)+sum(abs(int(r)) for r in rem[F:]))/(den*scale*Y);val=float(u)*np.pi**2;v=bar.copy();v[F:-1]+=2*job.x;print(it,'rank2',len(A),'upper',val,'trial',obj@v[:-1]*np.pi**2,'t',time.monotonic()-begin,flush=True)
 if val<best:
  best=val;head=dict(grids=grids,exact=str(u),decimal=val,fixed_den=T,fixed_p=P[:F].tolist());tmp=path.with_suffix('.tmp')
  with open(tmp,'w') as fp:
   fp.write(json.dumps(head,separators=(',',':'))[:-1]+',"rows":[')
   for h,k in enumerate(keep):
    i,z=raw[k];fp.write((',' if h else '')+json.dumps([2,i,labels[i].tolist(),z.tolist(),int(yy[k])],separators=(',',':')))
   fp.write(']}')
  tmp.replace(path)
 if val<6.09998:break
 act=np.array([raw[k][0] for k in np.argsort(yy)[-240:]],int);old=len(A)
 for frac in ([.27,1.] if it%3==0 else [.75]):
  xx=bar+(v-bar)*frac;ww=np.ascontiguousarray(xx[ids]*mul/4);scores=np.empty(M);cs(n,M,ptr(slots),ptr(ini),ptr(ww),ptr(scores));top=np.argsort(scores)[-520:];pick=np.unique(np.r_[top,act,rng.choice(M,420,replace=False)]);rr=slots[pick].copy();seed=np.ascontiguousarray(ini[pick],dtype='double');zz=np.zeros((len(pick),n,2),'int32');ang(len(pick),n,ptr(rr),ptr(ww),ptr(seed),2,45,100+it,ptr(zz));ini[pick]=zz
  for k,i in enumerate(pick):add(int(i),zz[k])
 # Preserve positive phase configurations as starts even when one profile has distant phase optima.
 inds=np.flatnonzero(yy>1000);inds=inds[np.argsort(yy[inds])[-160:]]
 if len(inds):
  cc=np.array([raw[k][0] for k in inds]);rr=slots[cc].copy();init=np.ascontiguousarray([raw[k][1] for k in inds],dtype='double');ww=np.ascontiguousarray(v[ids]*mul/4);zz=np.zeros((len(cc),n,2),'int32');ang(len(cc),n,ptr(rr),ptr(ww),ptr(init),1,55,it,ptr(zz))
  tt=np.arctan2(init[:,:,1],init[:,:,0]);motion=np.arctan2(zz[:,:,1],zz[:,:,0])-tt;motion=np.angle(np.exp(1j*(motion-np.angle(np.mean(np.exp(1j*motion),axis=1))[:,None])))
  for step in (.1,.5,1.):
   ph=tt+step*motion;vs=np.trunc(1e5*np.stack((np.cos(ph),np.sin(ph)),axis=2)).astype('int32')
   for i,h in zip(cc,vs):add(int(i),h)
 if len(raw)>6000:
  ii=np.unique(np.r_[np.flatnonzero(yy>350),np.arange(old,len(raw)),rng.choice(old,min(180,old),replace=False)]);A=[A[k] for k in ii];raw=[raw[k] for k in ii];seen={(i,z.tobytes()) for i,z in raw}
