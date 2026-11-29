from check_central import *
import math
home=Path(__file__).resolve().parent;root=home.parents[1];sys.path.insert(0,str(root/'opt26/fuse/oriented'));from weights import key,geometric_weights
for label,path in [('base',root/'opt26/fuse/verified-primal-final'),('wideoracle',root/'opt27/wide/wideoracle')]:
 zz=json.loads((path/'optimized-L0.json').read_text());T=zz['T'];p=zz['p'];g0=zz['grid'];G=json.loads((path/'optimized-L1.json').read_text())['grid'];base=F(json.loads((path/'optimized-L2.json').read_text())['rho']);old=F('68665643651704509/112000000000000000')-F('858259782336093/1400000000000000');base+=old;Q=10**9;n=14;center=(len(G)-2)//2;cc=(len(g0)-2)//2;K={k:i for i,k in enumerate(sorted(geometric_weights(14,g0)[0]))};gp=geometric_weights(28,G)[0];pp={k:F(p[K[key(n,k,cc,cc,len(g0)-1)]],T) for k in range(1,n)}
 for ks,ms in [([9,11,13],[1,3,5]),(list(range(1,14,2)),list(range(1,14,2)))]:
  doc=dict(steps=ks,Q=Q,p0=p,grid0=g0,T0=T,grid=G,base=str(base),tests=[]);cols=[];av=[]
  for f in ms:
   t=math.pi*f/14; ss=sum(float(pp[k])*(n-k)*math.sin(t*k) for k in pp);s=1 if ss>0 else -1;v=[[int(Q*math.cos(t*i/2)),int(Q*math.sin(t*i/2)*s)] for i in range(28)];doc['tests'].append(v);col=[F(0) for k in ks];a=F(0)
   for i,j in combinations(range(28),2):
    det=F(v[i][0]*v[j][1]-v[i][1]*v[j][0],Q**2);k=j-i;sk=min(k,28-k)
    if not k%2:a+=pp[k//2]*det/2
    elif sk in ks:col[ks.index(sk)]+=det
   av.append(a);cols.append(col)
  goals=[F(gp[key(28,k,center,center,len(G)-1)],128*28**2) for k in ks];ys=solve(list(zip(*cols)),goals);doc['increment']=str(sum(abs(y)*(1-a) for y,a in zip(ys,av)));dst=home/f'central_{label}_{len(ks)}.json';dst.write_text(json.dumps(doc,separators=(',',':')));check(dst,root/'opt26/fuse/oriented')
