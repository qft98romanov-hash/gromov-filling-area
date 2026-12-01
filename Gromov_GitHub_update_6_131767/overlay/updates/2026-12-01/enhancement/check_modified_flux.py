"""Exact nonnegativity of the old boundary row flux after midpoint columns."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
w=np.load(ROOT/'elliott/weights96.npy');n=96;den=80331904

def check(z):
    q=z['Q'];c=z['c'];cc=[c[0]]+[-c[96-k] for k in range(1,96)]
    vals=[]
    for a in range(96):
        out=[]
        # The new tents have a breakpoint at a+1/2.  The old endpoints
        # alone do not certify a piecewise-linear perturbed flux.
        for x2 in [2*a,2*a+1,2*a+2]:
            old2=0
            for d in range(1,96):
                lo2=abs(x2-2*d);hi2=192-abs(192-x2-2*d)
                for b in range(max(0,lo2//2),min(96,(hi2+1)//2)):
                    length2=max(0,min(hi2,2*b+2)-max(lo2,2*b))
                    old2+=int(w[d,a,b])*length2
            correction=0
            for k in range(96):
                d2=2*k+1;lo2=abs(x2-d2);hi2=192-abs(192-x2-d2)
                length2=max(0,min(hi2,1)-max(lo2,0))+max(0,min(hi2,192)-max(lo2,191))
                correction-=den*cc[k]*length2
            out.append(q*old2+correction)
        vals.append(out)
    score_num=sum(c)-2*c[0]
    assert score_num>=0
    neg=[(a,ends) for a,ends in enumerate(vals) if min(ends)<0]
    return {'passed_nonnegative':not neg,'minimum_halfgrid_numerator':min(map(min,vals)),
       'minimum_midpoint_numerator':min(v[1] for v in vals),
       'checked_points_per_old_bin':['a','a+1/2','a+1'],
       'proof_of_sufficiency':'the boundary row flux is affine between consecutive half-grid points',
       'row_flux_denominator':2*q*den,'negative_bins':neg,
       'midpoint_row_sign':'nonnegative because midpoint score is nonnegative',
       'consequence':'absolute coarea boundary action equals the signed boundary action' if not neg else 'absolute action may improve'}

if __name__=='__main__':
    f=Path(sys.argv[1]);out=check(json.loads(f.read_text()));print(json.dumps(out,indent=2))
    f.with_name(f.stem+'_flux_checked.json').write_text(json.dumps(out,indent=2)+'\n')
