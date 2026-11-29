from pathlib import Path
import time,sys,json,numpy as np
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r.parent.parent/'opt26'/'cap'));from conditional import certify_numerically
q=np.load(r/'data112.npz');rr=q['rr'];z=json.loads((r/'phase-tree'/'level112.json').read_text());p=np.array([v/z['T'] for v in z['p']]);iu,iv=np.triu_indices(112,1);n=112;B=np.zeros((n,n));B[iu,iv]=p[rr[0]];B-=B.T.copy();H=.5j*B;rest=np.r_[0,2:112];E=np.r_[0,np.arange(1,111,2)];O=np.r_[0,np.arange(2,111,2)]
assert not np.any(H[np.ix_(np.arange(2,112,2),np.arange(3,112,2))])
S=10**7;R=1.0013;N=64;vec=np.rint(S*R*np.c_[np.cos(np.arange(N)*2*np.pi/N),np.sin(np.arange(N)*2*np.pi/N)]).astype('int64');v=vec.astype(int).tolist()
for (x,y),(u,w) in zip(v,v[1:]+v[:1]):
 a=x*w-u*y;assert a>0 and a*a>=S*S*((u-x)**2+(w-y)**2)
def matrices(vect):
 a,b=vect;z=(a+1j*b)/S;K=H[np.ix_(rest,rest)].copy();K[0,:]+=z.conjugate()*H[1,rest];K[:,0]+=z*H[rest,1];c=-K[0,0].real;K[0,0]=0;return c,[-2j*K[np.ix_(tab,tab)] for tab in (E,O)]
if __name__=='__main__':
 start=time.monotonic();scores=[]
 for i in range(N):
  c,bs=matrices(v[i]);vals=[certify_numerically(M,[],1e-8,stop=-1)[0] for M in bs];total=c+sum(vals);scores.append(total);print(i,total,vals,c,round(time.monotonic()-start,1),flush=True)
 print('range',min(scores),max(scores),flush=True)
