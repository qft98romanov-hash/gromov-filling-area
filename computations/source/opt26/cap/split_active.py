import json,sys,os
from pathlib import Path
from itertools import combinations
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from branch_tree import solve
from torus_opt import construct,Q
from conditional import certify_numerically

def assess(data):
    c,states=data
    B=construct(np.array(c)/Q);m=len(B)
    val,v,G=certify_numerically(B,states,max_mu=3e-8,stop=-1)
    ds=np.maximum(v[:m],1e-12)
    diag=np.maximum(G.diagonal().real,1e-10)
    co=abs(G)/np.sqrt(diag[:,None]*diag[None,:])
    ranks=[(ds[i]*ds[j]/(ds[i]+ds[j])*(1-min(co[i,j],1))**2,i,j) for i,j in combinations(range(m-1),2) if (i,j) not in [x[:2] for x in states]]
    return val,max(ranks)[1:]
def init(data):
    c,cells=data
    B=construct(np.array(c)/Q);m=len(B)
    val,v,G=certify_numerically(B,cells,max_mu=1e-8,stop=.999995)
    # If nearly tight, rounding remains feasible owing to a small contraction of c below.
    return {'d':np.ceil((v[:m]+2e-11)*Q).astype(np.int64).tolist(),'t':np.maximum(0,np.rint(v[m:]*Q)).astype(np.int64).tolist()}
def build(source,target,count):
    d=json.loads(Path(source).read_text());c=d['c'];spl={tuple(s['path']):s['pair'] for s in d['splits']}
    ls=d['leaves'];states=[[(*spl[tuple(l['path'][:i])],j) for i,j in enumerate(l['path'])] for l in ls]
    with ProcessPoolExecutor(4) as ex:
        a=list(ex.map(assess,((c,s) for s in states)))
        order=sorted(range(len(ls)),key=lambda k:a[k][0],reverse=True)
        print('active',[(ls[k]['path'],a[k]) for k in order[:count+2]],flush=True)
        active={k:a[k][1] for k in order[:count]};new=[]; cs=[];paths=[]
        for k,l in enumerate(ls):
            if not k in active:
                new.append(l);continue
            pair=active[k];d['splits'].append({'path':l['path'],'pair':pair})
            for j in range(8):
                cs.append(states[k]+[(*pair,j)]);paths.append(l['path']+[j])
        # recompute interior witnesses for all leaves; gently decrease the common column
        c=[int(v*.995) for v in c];d['c']=c
        for k in range(len(ls)):
            if not k in active:cs.append(states[k]);paths.append(ls[k]['path'])
        new=[{'path':p,**w} for p,w in zip(paths,ex.map(init,((c,s) for s in cs)))]
        d['leaves']=new
        Path(target).write_text(json.dumps(d,separators=(',',':')))
if __name__=='__main__':build(sys.argv[1],sys.argv[2],int(sys.argv[3]))
