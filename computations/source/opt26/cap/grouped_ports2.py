from branch_tree import *
from conditional import certify_numerically
from torus_opt import construct
import numpy as np
def work(task):
    c,cs,st=task;B=construct(np.array(c)/Q)
    val,v,g=certify_numerically(B,cs,max_mu=3e-8,stop=st)
    return val, np.ceil((v[:len(B)]+2.e-11)*Q).astype(np.int64).tolist(),np.maximum(0,np.rint(v[len(B):]*Q)).astype(np.int64).tolist()
def run(source,out):
    data=json.loads(Path(source).read_text());c=data['c'];n=len(c);sp={tuple(s['path']):s['pair'] for s in data['splits']};states=[[(*sp[tuple(l['path'][:i])],j) for i,j in enumerate(l['path'])] for l in data['leaves']]
    tol=.00005;baseworks=[(c,cs,1-2*tol) for cs in states]
    with ProcessPoolExecutor(4) as ex:
        raw=list(ex.map(work,baseworks))
        hot=[i for i,(obj,d,t) in enumerate(raw) if obj>1-tol]
        print('hot',len(hot),[(i,round(raw[i][0],7)) for i in hot],flush=True)
        def match(i,side,ang):
            sel=[old for k,m,old in states[i] if (k,m)==(side,n)]
            if not sel:return 'new'
            return 'same' if (ang if side==0 else (-ang)%8) in sel else 'absent'
        cases=[(i,side,ang) for i in hot for side in [0,1] for ang in range(8) if match(i,side,ang)=='new']
        # In the odd parent the port ordering (n,1) is reversed from (1,n).
        jobs=[(c,states[i]+[(side,n,ang if side==0 else (-ang)%8)],1-2*tol) for i,side,ang in cases]
        more=dict(zip(cases,ex.map(work,jobs,chunksize=2)))
    up={}
    for side in [0,1]:
        up[side]=[max([raw[i][0] for i in range(len(raw)) if not i in hot]+[ (more[i,side,j][0] if match(i,side,j)=='new' else raw[i][0]) for i in hot if match(i,side,j)!='absent']) for j in range(8)]
    gap=1-(np.array(up[0])+np.array(up[1]))/2
    print('upperE',up[0],'upperO',up[1], 'gaps',gap, 'worst',min(gap),flush=True)
    json.dump({'raw':raw,'hot':hot,'extra':[(a,more[a]) for a in cases]},open(out,'w'),separators=(',',':'))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
