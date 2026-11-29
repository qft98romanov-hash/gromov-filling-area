import json,sys,os
from pathlib import Path
from itertools import combinations
import numpy as np
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
from torus_opt import construct,Q,W
from conditional import certify_numerically
from collections import deque
def solve(args):
    cols,cells=args; B=construct(np.array(cols)/Q); m=len(B)
    val,v,G=certify_numerically(B,cells,max_mu=3e-8)
    if val < .999999:
        ds=np.ceil((v[:m]+2e-11)*Q).astype(np.int64).tolist()
        ts=np.maximum(0,np.rint(v[m:]*Q)).astype(np.int64).tolist()
        return val,{'d':ds,'t':ts},None
    ds=v[:m];ds=np.maximum(ds,1e-12)
    baseline={tuple(x[:2]) for x in cells}
    diag=np.maximum(G.diagonal().real,1e-10)
    correlation=abs(G)/np.sqrt(diag[:,None]*diag[None,:])
    ranks=[(ds[i]*ds[j]/(ds[i]+ds[j])*(1-min(correlation[i,j],1))**2,i,j) for i,j in combinations(range(m),2) if (i,j) not in baseline]
    return val,None,max(ranks)[1:]
def run(factor,maxdepth,maxnodes,file):
    cap=json.loads(Path('caps/optimized_cap.json').read_text()); cols=[x*factor for x in cap['c']]
    frontier=[([],[])]; leaves=[];splits=[];fail=0;total=0
    with ProcessPoolExecutor(min(4,os.cpu_count() or 1)) as ex:
        for level in range(maxdepth+1):
            if not frontier:break
            if total + len(frontier)>maxnodes:break
            new=[]
            for (path,cs),(val,wit,pair) in zip(frontier,ex.map(solve,((cols,cs) for _,cs in frontier),chunksize=2)):
                total+=1
                if wit:
                    leaves.append({'path':path,**wit})
                elif level>=maxdepth:
                    fail+=1
                else:
                    splits.append({'path':path,'pair':pair})
                    for j in range(8):new.append((path+[j],cs+[(pair[0],pair[1],j)]))
            print('factor',factor,'level',level,'total',total,'leaves',len(leaves),'fail at frontier',len(new)//8,'maxdepth unresolved',fail,flush=True)
            frontier=new
    if frontier or fail:return False
    Path(file).write_text(json.dumps({'Q':Q,'c':cols,'splits':splits,'leaves':leaves},separators=(',',':')))
    return True
if __name__=='__main__':
    fac=int(sys.argv[1]);print('success',run(fac,int(sys.argv[2]),int(sys.argv[3]),'caps/branch-'+str(fac)+'.json'),flush=True)
