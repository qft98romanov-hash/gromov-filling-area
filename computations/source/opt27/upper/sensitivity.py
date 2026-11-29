"""Derivative of the rigorous, fixed-multiplier support bound when one inherited coefficient is freed."""
from solve import *
from geom import levels
idx=1; dos=sys.argv[2] if len(sys.argv)>2 else None
fn=home/f'upper{N}.json';cert=json.loads(fn.read_text());spec=[json.loads((old/f'oriented/joint_fixed-L{i}.json').read_text()) for i in range(3)]; keys=[sorted(geometric_weights(d.n,sp['grid'])[0]) for d,sp in zip(DS[:3],spec)]; base=spec[1];valid1=levels(spec[0],28,spec[1]['grid'],spec[1]['band']); valid2=levels(spec[1],56,spec[2]['grid'],spec[2]['band']);
for ii,inh,prop in [(1,valid1[2],dict(valid2[2])),(2,valid2[2],{})]:
 T=np.zeros(len(keys[ii]),dtype=object); er=np.zeros(len(keys[ii]),dtype=object)
 if ii==2:T=np.array(DS[2].weight.copy(),dtype=object)*2
 else:
  for k0,v in prop.items():
   if v is not None:T[v]+=int(DS[2].weight[k0])
 for l,ix,z,y in cert['rows']:
  if l<ii:continue
  d=DS[l]; kk=d.rr[ix];a,b=np.asarray(z,dtype='int64').T;dd=a[d.i]*b[d.j]-a[d.j]*b[d.i];
  for k,w in zip(kk,dd):
   if l==3 and k>=len(keys[2]):continue
   if l==ii or (ii==2 and l==3):er[k]+=2*int(w)*y
   else:
    if k in prop and prop[k] is not None: er[prop[k]]+=int(w)*y
 sb=[]
 for k,old_id in inh:
  # T/(2*128*n^2) and exact tested dual expression / (2*10^10*10^11)
  r=Fraction(T[k],2*128*56**2)-Fraction(er[k],2*10**21);v=keys[ii][k];idx1,idx2=spec[ii]['grid'][v[1]:v[1]+2],spec[ii]['grid'][v[2]:v[2]+2];sb.append((abs(r),r,k,v,idx1,idx2,old_id))
 sb.sort(reverse=True);out=[dict(residual=str(rr),derivative=float(rr)*np.pi**2,pair=list(map(int,v)),key=int(k),bins=[[a/8 for a in aa],[a/8 for a in bb]],inherited=None if o is None else int(o)) for val,rr,k,v,aa,bb,o in sb];(home/f'release_directions{ii}.json').write_text(json.dumps(out,indent=2));print('level',DS[ii].n,out[:6],flush=True)
