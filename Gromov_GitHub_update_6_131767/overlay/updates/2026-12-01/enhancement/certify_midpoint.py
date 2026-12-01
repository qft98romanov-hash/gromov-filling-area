"""Create and exactly check a rational midpoint-column certificate.

Only the search reads floating point. The separate verifier reconstructs the
integer matrix from coefficients and performs conservative integer Schur steps.
"""
from pathlib import Path
from fractions import Fraction
import json,math,hashlib

ROOT=Path(__file__).resolve().parents[1]

def nearest(a,p):
    return (2*a+p)//(2*p)

def integer_positive(re,im):
    """Rounded Schur lower bound. Arbitrary precision integers only."""
    n=len(re);re=[list(z) for z in re];im=[list(z) for z in im]
    pivots=[]
    for k in range(n):
        p=re[k][k]
        if p<=0:return False,pivots,{'pivot_index':k,'pivot':p}
        pivots.append(p)
        r=n-k-1
        for i in range(k+1,n):
            a,b=re[i][k],im[i][k]
            for j in range(k+1,i+1):
                c,e=re[j][k],im[j][k]
                re[i][j]-=nearest(a*c+b*e,p)
                im[i][j]-=nearest(b*c-a*e,p)
            re[i][i]-=r
    return True,pivots,{}

def verify(doc):
    n=doc['n'];den=doc['norm_denominator'];q=doc['Q']
    ds=doc['d'];cs=doc['c'];ww=doc['weight_numerators']
    assert len(ds)==n+1 and len(cs)==n and len(ww)==n*(n-1)//2
    assert all(isinstance(x,int) for x in ds+cs+ww)
    assert all(x>=0 for x in ds) and sum(ds)<=q
    re=[[0]*(n+1) for _ in range(n+1)]
    im=[[0]*(n+1) for _ in range(n+1)]
    for i in range(n+1):re[i][i]=2*den*ds[i]
    pos=0
    for i in range(n):
        for j in range(i+1,n):
            im[j][i]=-q*ww[pos];pos+=1
        im[n][i]=den*cs[i]
    ok,pivots,details=integer_positive(re,im)
    assert ok,details
    score=Fraction(sum(cs)-2*cs[0],q)
    gain=score/(2*n)
    base=Fraction(2395288871,3855931392)
    return {'passed':True,'integer_matrix_dimension':n+1,'matrix_scale':2*den*q,
       'min_checked_pivot':min(pivots),'trace':str(Fraction(sum(ds),q)),
       'score':str(score),'gain_pi_squared':str(gain),'bound_pi_squared':str(base+gain),
       'bound_decimal':float(base+gain)*math.pi**2,'gain_decimal':float(gain)*math.pi**2}

def create():
    z=json.loads((ROOT/'enhancement/midpoint_float.json').read_text())
    q=10**17
    # Small contraction opens a visible positive margin while preserving W.
    for numerator in [999999,99999,9999,999,99]:
        denominator=10**len(str(numerator));factor=Fraction(numerator,denominator)
        d=[math.floor(x*q) for x in z['d']]
        c=[round(x*q*float(factor)) for x in z['c']]
        doc={'schema':'midpoint-column-v1','n':96,'Q':q,'norm_denominator':80331904,
          'source_commit':'7125c395d135aa86b8dd447774d25e5e0c7c681e',
          'source_profile':[95]+list(range(95,0,-1)),
          'weight_numerators':z['weight_numerators'],'d':d,'c':c,
          'search_contraction':str(factor)}
        try:out=verify(doc)
        except AssertionError as ex:
            print('failed contraction',factor,ex,flush=True);continue
        path=ROOT/'enhancement/midpoint_certificate.json'
        path.write_text(json.dumps(doc,indent=2)+'\n')
        out['certificate_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        (ROOT/'enhancement/midpoint_checked.json').write_text(json.dumps(out,indent=2)+'\n')
        print(json.dumps(out,indent=2),flush=True);return
    raise RuntimeError('No exact certificate produced')

if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        print(json.dumps(verify(json.loads(Path(sys.argv[1]).read_text())),indent=2))
    else:create()
