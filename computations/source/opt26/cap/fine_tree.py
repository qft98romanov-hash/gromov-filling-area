import json,sys,os
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from torus_opt import construct,Q
import conditional
from phase_arc import advance,terms_for
conditional.details=lambda cs:[(i,j,(float(a)+1j*float(b))/2,float(c)) for i,j,a,b,c in cs]
def attempt(args):
    cols,st=args;m=len(cols)+1;B=construct(np.array(cols)/Q)
    val,v,G=conditional.certify_numerically(B,terms_for(st),max_mu=3e-8)
    if val < .999999:
        return {'d':np.ceil((v[:m]+2e-11)*Q).astype(np.int64).tolist(),'t':np.maximum(0,np.rint(v[m:]*Q)).astype(np.int64).tolist()},None
    ds=np.maximum(v[:m],1e-12);diag=np.maximum(G.diagonal().real,1e-10)
    corr=abs(G)/np.sqrt(diag[:,None]*diag[None,:])
    scores=[]
    for i,j in combinations(range(m),2):
        if (i,j) in st:
            _,lo,hi=st[i,j]
            if hi-lo<F(1,64):continue
        score=ds[i]*ds[j]/(ds[i]+ds[j])*(1-min(corr[i,j],1))**2
        if (i,j) in st:score*=2
        scores.append((score,i,j))
    return None,max(scores)[1:]
def main(cols,limit,maxdepth,name):
    front=[([],{})];le=[];spl=[];fail=0;tot=0
    with ProcessPoolExecutor(min(4,os.cpu_count() or 1)) as ex:
        for depth in range(maxdepth+1):
            if not front or tot+len(front)>limit:break
            new=[]
            for (path,state),(wit,pair) in zip(front,ex.map(attempt,((cols,st) for _,st in front),chunksize=2)):
                tot+=1
                if wit:le.append({'path':path,**wit})
                elif depth==maxdepth:fail+=1
                else:
                    spl.append({'path':path,'pair':pair})
                    for num in range(2 if pair in state else 8):
                        new.append((path+[num],advance(state,pair,num)))
            front=new
            print(name,depth,'checked',tot,'leaves',len(le),'next',len(new),'failed',fail,flush=True)
    if not front and not fail:
        Path(name).write_text(json.dumps({'Q':Q,'c':cols,'splits':spl,'leaves':le},separators=(',',':')))
        return True
    return False
if __name__=='__main__':
    fac=int(sys.argv[1]);cc=json.loads(Path('caps/optimized_cap.json').read_text())['c']
    print('success',main([c*fac for c in cc],int(sys.argv[2]),int(sys.argv[3]),'caps/fine-'+str(fac)+'.json'))
