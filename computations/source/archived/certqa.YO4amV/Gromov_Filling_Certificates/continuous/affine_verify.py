"""Rigorous signed comparisons for affine mixtures of the sine and Züst kernels.
Needs the companion verify_folded_kernel.py. One-sided grid estimates are integer.
"""
from fractions import Fraction as F
from verify_folded_kernel import sine_table, lower_product, upper_product, SCALE
import numpy as np
import sys

def test(n,profile):
    low,up=sine_table(n)
    def trmin(l,h):return np.minimum(low[l],low[h])
    def trmax(l,h):return np.where((l<=n)&(n<=h),SCALE,np.maximum(up[l],up[h]))
    def cm(L,U):return trmin(n+L,n+U)
    def cx(L,U):return trmax(n+L,n+U)
    a=n//32 if profile=='plus' else n//16
    b=n//64 if profile=='plus' else n//128
    index=np.arange(n+1,dtype=np.int64);L=n//2-2*b-a;pos=lambda v:np.maximum(v,0)
    f=L-pos(index-a)+2*pos(index-(n//2-b))-2*pos(index-(n//2+b))+pos(index-(n-a))
    mx=index+f;mn=index-f
    if profile=='plus':phase=np.repeat([0,32],n//2)
    else:
        pp=[3,13]+[22]*14;phase=np.repeat(pp+[64-z for z in pp[::-1]],n//32)
    cmax=cx(2*np.minimum(f[1:],f[:-1]),2*np.maximum(f[1:],f[:-1]))
    cmin=cm(2*np.minimum(f[1:],f[:-1]),2*np.maximum(f[1:],f[:-1]))
    c2max=upper_product(cmax,cmax); c2min=lower_product(cmin,cmin)
    sl=sh=zl=zh=0
    for i in range(n):
        j=np.flatnonzero(phase>phase[i])
        if not len(j):continue
        ps=phase[j]-phase[i];slp=low[ps*(n//32)];shp=up[ps*(n//32)]
        al=[(mn[j]-mn[i+1],mn[j+1]-mn[i]),(mx[j]-mx[i+1],mx[j+1]-mx[i]),
            (n+mx[j]-mn[i+1],n+mx[j+1]-mn[i]),(n+mn[j]-mx[i+1],n+mn[j+1]-mx[i])]
        g0=g1=np.full(len(j),SCALE,dtype='int64')
        for l,h in al:
            assert np.all((0<=l)&(l<=h)&(h<=2*n))
            g0=lower_product(g0,trmin(l,h));g1=upper_product(g1,trmax(l,h))
        ang=(2*(j-i-1),2*(j-i+1));sm=trmin(*ang);sx=trmax(*ang)
        d0=lower_product(lower_product(lower_product(sm,sm),c2min[i]),c2min[j])
        d1=upper_product(upper_product(upper_product(sx,sx),c2max[i]),c2max[j])
        pl=4*g0*SCALE//d1
        # D <= sin²(delta) since sin²u + sin²v - 2 cos(delta) sin u sin v >= 0.
        p_cap=(SCALE*SCALE+lower_product(c2min[i],c2min[j])-1)//lower_product(c2min[i],c2min[j])
        dpos=np.maximum(d0,1)
        ph=np.where(d0==0,p_cap,np.minimum(p_cap,(4*g1*SCALE+dpos-1)//dpos))
        assert np.all((0<=pl)&(pl<=ph)&(ph<=800*SCALE))
        def roots(k):
            m=k*SCALE; g=np.sqrt(m).astype(np.int64);g-=g*g>m
            assert np.all((g*g<=m)&((g+1)**2>m));return g
        r0=roots(pl);r1=roots(ph)+1
        sl+=int(lower_product(lower_product(lower_product(pl,r0),sm),slp).sum())
        sh+=int(upper_product(upper_product(upper_product(ph,r1),sx),shp).sum())
        zl+=int(lower_product(pl,slp).sum());zh+=int(upper_product(ph,shp).sum())
    unit=F(1,n*n*SCALE)
    return (4*sl*unit,4*sh*unit,F(3141592653589793238,10**18)*zl*unit,F(3141592653589793239,10**18)*zh*unit)

if __name__=='__main__':
    n=int(sys.argv[1]); typ=sys.argv[2]; out=test(n,typ)
    print(n,typ)
    for s,v in zip(('S-low','S-high','Z-low','Z-high'),out): print(s,v,float(v))
