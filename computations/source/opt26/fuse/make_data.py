import sys, json, numpy as np, time
from pathlib import Path
from itertools import combinations
sys.path.insert(0,str(Path(__file__).parent/'oriented'))
from geom import profiles,levels
root=Path(__file__).parent
rows=[]; nvar=0; old=None
for i in range(3):
    c=json.loads((root/'oriented'/f'joint_fixed-L{i}.json').read_text()); n=c['n'];g=c['grid']; start=time.monotonic()
    if old is None:
        keys,weight,pats=profiles(n,g)
        new=list(range(len(keys)));inh=[]
    else:
        weight,pats,inh,new=levels(old,n,g,c['band'])
    ids=np.full(len(weight),-1,dtype=int); den=np.zeros(len(weight),dtype=int)
    for j,k in enumerate(new):ids[k]=nvar+j;den[k]=1
    for k,k0 in inh:
        if k0 is not None: ids[k]=ids0[k0];den[k]=den0[k0]*2
    nvar+=len(new)
    rr=np.array(pats,dtype='int16'); d=np.array(c['d'],dtype='int64')/c['T']; p=np.array(c['p'])/c['T']
    np.savez(root/f'data{i}',n=n,ids=ids,den=den,rr=rr,weight=np.array(weight),original=p,diag=d)
    print(i,n,len(weight),len(new),nvar,rr.shape,round(time.monotonic()-start,2),flush=True)
    old=c;ids0=ids;den0=den
