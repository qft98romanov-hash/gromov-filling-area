"""Lift the phase-certified midpoint correction to ordinary pair weights at twice the grid."""
import json,sys
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as F
from bisect import bisect_right
from verify_branch import get_boundary,verify
from weights import geometric_weights,key

def lift(source,phasefile,outpath):
    base=json.loads(Path(source).read_text());phase=json.loads(Path(phasefile).read_text())
    count,extra,expected=verify(source,phasefile)
    n=base['n'];N=2*n;Q=phase['Q'];T=base['T'];g=base['grid'];orig=phase['c']
    # Average with the orientation-corrected reflection of the circle about the midpoint.
    c=[F(x,2*Q) for x in orig]
    for i,x in enumerate(orig):
        j=1-i
        c[j%n]+=F(-x if j>=0 else x,2*Q)
    assert sum(c)-2*c[0]==extra
    G=sorted({2*x for x in g}|{4*N-8,-4*N+8});m=len(G)-1
    weights=geometric_weights(N,G)[0];oldkeys={k:i for i,k in enumerate(sorted(geometric_weights(n,g)[0]))}
    parent_labels=[bisect_right([4*x for x in g],lo+hi)-1 for lo,hi in zip(G,G[1:])]
    # (ordered pair, endpoint that carries the cutoff, high or low interval) -> weight.
    caps=defaultdict(F)
    for parity in range(2):
        for j in range(2*n):
            middle=parity+2*j+1;s1=1 if (middle//N)%2==0 else -1
            I=middle%N
            for a,v in enumerate(c):
                anchor=parity+2*(j+a);s2=1 if (anchor//N)%2==0 else -1
                J=anchor%N
                caps[min(I,J),max(I,J),I,s1]+=v*s1*s2*(1 if I<J else -1)/2
    edge=4*N-8
    def get(i,j,u,v):
        k=j-i
        if not k%2:
            K=key(n,k//2,parent_labels[u],parent_labels[v],len(g)-1)
            return F(base['p'][oldkeys[K]],2*T)
        value=F(0)
        for I,row in ((i,u),(j,v)):
            if G[row]>=edge:value+=caps[i,j,I,1]
            if G[row+1]<=-edge:value+=caps[i,j,I,-1]
        return value
    coeff=[get(0,k,u,v) for k,u,v in sorted(weights)]
    nums=[int(y*(4*Q*T)) for y in coeff]
    assert all(F(x,4*Q*T)==y for x,y in zip(nums,coeff))
    rho=F(sum(v*nums[i] for i,(_,v) in enumerate(sorted(weights.items()))),128*N*N*4*Q*T)
    assert rho==expected,(rho,expected)
    # Check the rotations of the cap coefficients on all coordinate pairs. The even-separation terms
    # are by construction the inherited level and already have the required symmetry.
    lookup=dict(zip(sorted(weights),coeff))
    for i in range(N):
        for j in range(i+1,N):
            k=j-i
            if not k%2:continue
            for u in range(m):
                for v in (0,m-1):
                    K=key(N,k,u,v,m)
                    if K in lookup:assert get(i,j,u,v)==lookup[K]
            for u in (0,m-1):
                for v in range(m):
                    K=key(N,k,u,v,m)
                    if K in lookup:assert get(i,j,u,v)==lookup[K]
    Path(outpath).write_text(json.dumps({'n':N,'grid':G,'T':4*Q*T,'p':nums,'rho':str(rho),'note':'norm certified by the mean of the two rotated parent calibrations'},separators=(',',':')))
    print(N,len(weights),'pair weights, exact integral',rho,flush=True)
    return rho
if __name__=='__main__':lift(*sys.argv[1:])
