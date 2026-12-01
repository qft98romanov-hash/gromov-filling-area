"""Search conditional PSD certificates on an exhaustive octant tree."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
ROOT=Path(__file__).resolve().parents[1]

from conditional import certify_numerically,DIRECTIONS
from midpoint_constants import W,N

def run_node(arg):
    factor,cells,path,source=arg
    doc=json.loads(Path(source).read_text())
    c=np.array(doc['c'],float)/doc['Q']*factor
    B=np.zeros((N+1,N+1));B[:N,:N]=W;B[:N,N]=-c;B[N,:N]=c
    val,v,G=certify_numerically(B,cells,max_mu=1e-9,stop=.99999)
    if val<.999995:
        return path,cells,float(val),{'d':v[:N+1].tolist(),'t':v[N+1:].tolist()},None
    ds=np.maximum(v[:N+1],1e-12);dg=np.maximum(G.diagonal().real,1e-10)
    corr=np.minimum(1,abs(G)/np.sqrt(dg[:,None]*dg[None,:]))
    used={tuple(x[:2]) for x in cells}
    rank=[(ds[i]*ds[j]/(ds[i]+ds[j])*(1-corr[i,j])**2,i,j) for i,j in combinations(range(N+1),2) if (i,j) not in used]
    return path,cells,float(val),None,max(rank)[1:]

def run(factor,maxdepth=8,maxnodes=5000,workers=2,source=None,resume=False):
    source=str(Path(source).resolve()) if source else str(ROOT/'enhancement/midpoint_certificate.json')
    start=time.time();frontier=[([],[])];leaves=[];splits=[];bad=[];total=0
    label='' if Path(source).stem=='midpoint_certificate' else '_'+Path(source).stem
    target=ROOT/f'enhancement/phase_tree{label}_{factor:g}.json'
    startdepth=0
    if resume and target.exists():
        old=json.loads(target.read_text());frontier=old['unresolved'];leaves=old['leaves'];splits=old['splits'];total=old['total']
        if not frontier:return True
        startdepth=min(len(p) for p,_ in frontier)
    with ProcessPoolExecutor(workers) as ex:
        for depth in range(startdepth,maxdepth+1):
            if not frontier:break
            if total+len(frontier)>maxnodes:
                bad.extend(frontier);break
            future=ex.map(run_node,((factor,cells,path,source) for path,cells in frontier),chunksize=1)
            new=[];vmax=-1
            for path,cells,val,wit,pair in future:
                total+=1;vmax=max(vmax,val)
                if wit:leaves.append({'path':path,'cells':cells,'value':val,**wit})
                elif depth>=maxdepth:bad.append((path,cells))
                else:
                    splits.append({'path':path,'pair':list(pair),'value':val})
                    for j in range(8):new.append((path+[j],cells+[(pair[0],pair[1],j)]))
            doc={'factor':factor,'column_certificate':source,'leaves':leaves,'splits':splits,'unresolved':bad+new,'total':total,'elapsed':time.time()-start}
            target.write_text(json.dumps(doc,separators=(',',':')))
            print('factor',factor,'depth',depth,'nodes',total,'leaves',len(leaves),'new',len(new),'bad',len(bad),'vmax',vmax,'seconds',time.time()-start,flush=True)
            frontier=new
    done=not frontier and not bad
    print('DONE',done,flush=True)
    return done

if __name__=='__main__':run(float(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 8,int(sys.argv[3]) if len(sys.argv)>3 else 5000,int(sys.argv[4]) if len(sys.argv)>4 else 2,sys.argv[5] if len(sys.argv)>5 and sys.argv[5]!='default' else None,len(sys.argv)>6 and sys.argv[6]=='resume')
