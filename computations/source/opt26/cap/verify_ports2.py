"""Certify a genuine new midpoint cap on the doubled 112-grid."""
from verify_branch import get_boundary,verify,positive,DIRECTIONS
from fractions import Fraction as F
from pathlib import Path
import json,sys
from itertools import combinations
def leaf_bound(base,ed,c,Q,d,t,conditions):
    n=base['n'];m=n+1;T=base['T']
    assert len(d)==m and len(t)==len(conditions)
    assert all(type(a)==int and a>=0 for a in d+t)
    re=[[0]*m for _ in range(m)];im=[[0]*m for _ in range(m)]
    for i in range(m):re[i][i]=2*T*d[i]
    for w,(i,j) in zip(ed,combinations(range(n),2),strict=True):im[i][j]=Q*w
    for i,s in enumerate(c):im[i][n]=-T*s
    budget=1000*sum(d)
    for ta,(i,j,ang) in zip(t,conditions,strict=True):
        a,b=DIRECTIONS[ang];re[i][j]-=ta*T*a;im[i][j]-=ta*T*b
        budget-=ta*(1306 if a and b else 923)
    positive(re,im)
    return F(budget,1000*Q)

def check(source,parentfile,additional):
    count,oldextra,rho=verify(source,parentfile);base,ed=get_boundary(source)
    parent=json.loads(Path(parentfile).read_text());proof=json.loads(Path(additional).read_text())
    n=base['n'];Q=parent['Q'];c=parent['c']
    sp={tuple(s['path']):s['pair'] for s in parent['splits']}
    al=[l['path'] for l in parent['leaves']]
    cs=[[(*sp[tuple(p[:i])],a) for i,a in enumerate(p)] for p in al]
    assert len(proof['raw'])==len(cs)
    hot=set(proof['hot']);assert len(hot)==len(proof['hot']) and hot <= set(range(len(cs)))
    extra={tuple(idx):row for idx,row in proof['extra']}
    def match(i,side,ang):
        labels={a for k,m,a in cs[i] if (k,m)==(side,n)}
        assert len(labels)<=1
        if not labels:return 'new'
        return 'same' if (ang if side==0 else (-ang)%8) in labels else 'absent'
    assert set(extra)=={(i,s,j) for i in hot for s in range(2) for j in range(8) if match(i,s,j)=='new'}
    common=[leaf_bound(base,ed,c,Q,*proof['raw'][i][1:],cs[i]) for i in range(len(cs)) if i not in hot]
    bounds=[[],[]]
    for side in [0,1]:
        for j in range(8):
            active=[]
            for i in sorted(hot):
                status=match(i,side,j)
                if status=='absent':continue
                if status=='same':
                    active.append(leaf_bound(base,ed,c,Q,*proof['raw'][i][1:],cs[i]));continue
                _,d,t=extra[i,side,j]
                active.append(leaf_bound(base,ed,c,Q,d,t,cs[i]+[(side,n,j if side==0 else (-j)%8)]))
            bounds[side].append(max(common+active))
    reserve=min(1-(a+b)/2 for a,b in zip(*bounds))
    assert reserve>0
    improved=rho+reserve/(4*n)
    print('Parent leaves',len(cs),'conditional matrices',len(common)+len(extra),'shared budget',reserve,'final coefficient',improved)
    return reserve,improved
if __name__=='__main__':check(*sys.argv[1:])
