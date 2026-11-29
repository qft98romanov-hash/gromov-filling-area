from multilevel import *
from verify import witness
data=np.load(sys.argv[1]);parentfile=str(data['parent']);parent=json.loads(Path(parentfile).read_text())
n=int(data['n']);grid=data['grid'].tolist();band=float(data['band'])
weights,patterns,inh,new=levels(parent,n,grid,band)
Q=10**8;P=parent['T'];rnum=round(float(data['r'])*Q);assert rnum>=0
p=[0]*len(weights)
for i,w in zip(new,data['w']):p[i]=round(w*Q)*2*P
for i,j in inh:p[i]=0 if j is None else rnum*parent['p'][j]
diags=[]
for pattern,row in zip(patterns,data['d']):
    raw=[round(y*Q) for y in row];pad=1
    while True:
        cert=[(x+pad)*2*P for x in raw]
        if witness(n,pattern,p,cert):break
        pad*=2
    diags.append(cert)
T=max(max(map(sum,diags)),2*P*rnum)
rho=Fraction(sum(x*y for x,y in zip(weights,p)),128*n*n*T)
out=Path(sys.argv[1]).with_suffix('.json')
out.write_text(json.dumps(dict(n=n,grid=grid,T=T,p=p,d=diags,rho=str(rho),band=band,parent=parentfile,rnum=rnum),separators=(',',':')))
print(n,len(patterns),rho,float(rho)*np.pi**2)
