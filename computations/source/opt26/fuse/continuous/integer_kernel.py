"""Exact membership obstruction for the four-harmonic kernel family. Run with Python and NumPy."""
import sys
from fractions import Fraction as F
import numpy as np
from math import isqrt

N=2*(int(sys.argv[1]) if len(sys.argv)>1 else 2048)
assert N in (1024, 2048, 4096, 8192)  # twice the number of integration cells per coordinate
Q=2**23
# Rigorous pi interval by the alternating expansion in Machin's identity.
def atan(x):
    v=sum(F((-1)**j,(2*j+1)*x**(2*j+1)) for j in range(32))
    return v,v+F(1,65*x**65)
a,b=atan(5); c,e=atan(239)
pil,pih=F(3141592653589793238,10**18),F(3141592653589793239,10**18)
assert pil<16*a-4*e<16*b-4*c<pih

def sin_scaled(k):
    if k==0:return (0,0)
    if k==N:return (Q,Q)
    x=pil*k/(2*N); y=pih*k/(2*N)
    def poly(t,terms):
        v=t; acc=t
        for j in range(1,terms):
            v=-v*t*t/((2*j)*(2*j+1)); acc+=v
        return acc
    lower=Q*poly(x,8); upper=Q*poly(y,9)
    return lower.numerator//lower.denominator, -(-upper.numerator//upper.denominator)
table=np.array([sin_scaled(k) for k in range(N+1)],dtype=np.int64)
# angles k*pi/(2N), each sine used below has 0<=k<=2N. Cosines can have -N<=k<=N.
slo=np.concatenate((table[:,0],table[-2::-1,0])); shi=np.concatenate((table[:,1],table[-2::-1,1]))
def sinmin(l,h):return np.minimum(slo[l],slo[h])
def sinmax(l,h):return np.where((l<=N)&(N<=h),Q,np.maximum(shi[l],shi[h]))
def cosmin(l,h):return sinmin(l+N,h+N)
def cosmax(l,h):return sinmax(l+N,h+N)
def down(x,y):return (x*y)//Q
def up(x,y):return (x*y+Q-1)//Q
nf=N
N=240
phase_data=np.array([0, 25, 90, 165, 246, 248, 246, 244, 242, 241, 240, 239, 239, 238, 238, 238, 237, 237, 237, 236, 236, 235, 234, 233, 231, 229, 227, 229, 310, 385, 450, 475], dtype=np.int64)
# phi is a multiple of pi/480.
st=np.array([sin_scaled(k) for k in range(241)],dtype=np.int64)
def phase_bounds(angles):
    a=angles%960
    mag=np.minimum(a%480,480-(a%480));pos=a<480
    return np.where(pos,st[mag,0],-st[mag,1]),np.where(pos,st[mag,1],-st[mag,0])
N=nf
def mul_interval(xlo,xhi,ylo,yhi):
 vals=np.stack(np.broadcast_arrays(xlo*ylo,xlo*yhi,xhi*ylo,xhi*yhi))
 return vals.min(axis=0)//Q,(vals.max(axis=0)+Q-1)//Q
def polynomials(l,u):
 # Horner evaluated on y=sin^2(psi). 
 yield Q,Q
 yield 3*Q-4*u,3*Q-4*l
 # derivatives localized to narrower intervals by Bernstein center shift around y=1/2.
 a,b=16*l-20*Q,16*u-20*Q
 a,b=mul_interval(l,u,a,b); yield a+5*Q,b+5*Q
 a,b=-64*u+112*Q,-64*l+112*Q
 a,b=mul_interval(l,u,a,b);a-=56*Q;b-=56*Q
 a,b=mul_interval(l,u,a,b);yield a+7*Q,b+7*Q
def sqr_bounds(x,upper):
 y=x*Q
 t=np.sqrt(y).astype(np.int64)
 t -= t*t>y
 assert np.all(t*t<=y) and np.all((t+1)*(t+1)>y)
 return t+(upper & (t*t!=y))
class Field:
    def __init__(self,g0,g1):
        f0=np.clip(N//2-g0,-3*N//8,3*N//8)
        f1=np.clip(N//2-g1,-3*N//8,3*N//8)
        self.x0=g0;self.x1=g1
        self.v0=g0+f0;self.v1=g1+f1;self.w0=g0-f0;self.w1=g1-f1
        self.c0=cosmin(2*f1,2*f0);self.c1=cosmax(2*f1,2*f0)
        self.cq0=down(self.c0,self.c0);self.cq1=up(self.c1,self.c1)
    def bounds(self,i,jj):
        v0,v1,w0,w1=self.v0,self.v1,self.w0,self.w1
        def s(l,u): return sinmin(l,u), sinmax(l,u)
        def c(l,u): return cosmin(l,u), cosmax(l,u)
        a,b=s(w0[jj]-w1[i],w1[jj]-w0[i]);e,g=s(v0[jj]-v1[i],v1[jj]-v0[i])
        h,k=c(v0[jj]-w1[i],v1[jj]-w0[i]);l,m=c(w0[jj]-v1[i],w1[jj]-v0[i])
        ylo=4*down(down(down(a,e),h),l);yhi=4*up(up(up(b,g),k),m)
        dlo=down(self.cq0[i],self.cq0[jj]);dhi=up(self.cq1[i],self.cq1[jj])
        yl=(ylo*Q)//dhi; yh=np.minimum(Q,(yhi*Q+dlo-1)//dlo)
        sm,sx=s(2*(self.x0[jj]-self.x1[i]),2*(self.x1[jj]-self.x0[i]))
        denhi=up(sx,sx);denlo=down(sm,sm)
        pl=yl*Q//denhi
        ph=(Q*Q+np.maximum(self.cq0[i],self.cq0[jj])-1)//np.maximum(self.cq0[i],self.cq0[jj])
        pos=denlo>0
        ph[pos]=np.minimum(ph[pos],(yh[pos]*Q+denlo[pos]-1)//denlo[pos])
        yl=np.maximum(yl,down(pl,down(sm,sm))); yh=np.minimum(yh,up(ph,up(sx,sx)))
        al=down(pl,sqr_bounds(yl,False)); ah=up(ph,sqr_bounds(yh,True))
        return yl,yh,al,ah,sm,sx
n=N//2
phases=phase_data[np.arange(n)//(n//32)]
ind=np.arange(n,dtype=np.int64)
cell=Field(2*ind,2*ind+2); center=Field(2*ind+1,2*ind+1)
middle=(ind>=n//8)&(ind<7*n//8)
ls=np.zeros(4,np.int64);hs=np.zeros(4,np.int64)
for i in range(n):
    j=np.flatnonzero((ind>i)&(phases!=phases[i])&~(middle[i]&middle))
    if not len(j): continue
    p0,p1=phase_bounds(phases[j]-phases[i]);
    yl,yh,l,u,sm,sx=cell.bounds(i,j)
    ml,mh,cl,ch,dummy,dummy=center.bounds(i,j)
    vl,vh=mul_interval(l,u,p0,p1); tl,th=mul_interval(cl,ch,p0,p1)
    # All derivative upper bounds are integers in units of 1/R.
    # Saturated upper bounds cause fallback to the direct value interval.
    R=1024; LIM=1_200_000_000
    def ceildiv(x,y): return (x+y-1)//y
    def M(a,b):
        # The largest input is LIM, so the product fits in int64.
        return np.where((a>=LIM)|(b>=LIM),LIM,np.minimum(LIM,ceildiv(a*b,R)))
    def add(*terms):
        return np.minimum(LIM,sum(terms))
    def mult(k,a): return np.minimum(LIM,k*a)
    good=(sm>0)&(yl>0)
    cot=ceildiv(R*Q,np.maximum(sm,1))
    srL=np.maximum(sqr_bounds(yl,False),1)
    srH=ceildiv(R*sqr_bounds(yh,True),Q)
    both=~middle[j]&~middle[i]
    fi=np.where(middle[j],i,j); cen=np.where(middle[j],j,i)
    xpos=np.where(fi>=7*n//8,fi-n,fi)
    k0=np.minimum(abs(xpos),abs(xpos+1))*4
    diff=np.maximum(0,cosmax(k0,k0)-cosmin(N//4,N//4))
    se=sinmin(N//4,N//4)
    sc=cell.c0[cen]
    flat=np.where(both,ceildiv(R*Q*sx,se*se),ceildiv(R*Q*sx,se*sc))
    cent=np.where(both,flat,M(ceildiv(R*Q*diff,se*sc),ceildiv(R*Q,sc)))
    ddflat=ceildiv(R*Q*Q,cell.c0[i]*cell.c0[j])
    ddcent=np.where(both,ddflat,mult(2,M(cent,ceildiv(R*Q,sc))))
    # Rational formula for the Peano remainder bound in a rectangle.
    phase_abs=np.maximum(abs(p0),abs(p1))
    for im,((pp0,pp1),(pm0,pm1)) in enumerate(zip(polynomials(yl,yh),polynomials(ml,mh))):
        m=2*im+1
        dl,dh=mul_interval(vl,vh,pp0,pp1); ml0,mh0=mul_interval(tl,th,pm0,pm1)
        G=np.minimum(R,m*M(M(srH,srH),srH))
        G1=np.minimum((2+m)*R,3*m*srH)
        G2=add((2+m*m)*R,ceildiv(3*m*R*Q,srL))
        cot2=M(cot,cot)
        h2=add(M(G2,add(M(flat,flat),M(cent,cent))),
               M(G1,add(ddflat,ddcent)),
               mult(4,M(M(cot,G1),add(flat,cent))),
               mult(2,M(add(2*R,mult(6,cot2)),G)))
        h2=M(cot2,h2)
        # |cot delta| <= 1/sin delta; hence the same cot2 also controls
        # the outside 1/sin² delta. The factor 22/7 is strictly above pi.
        use=good & (h2<LIM)
        r=ceildiv(phase_abs*h2*484,49*n*n*24*R)
        dl=np.where(use,np.maximum(dl,ml0-r),dl);dh=np.where(use,np.minimum(dh,mh0+r),dh)
        assert np.all(dl<=dh)
        ls[im]+=dl.sum();hs[im]+=dh.sum()
lo=4*ls/(n*n*float(Q)); hi=4*hs/(n*n*float(Q))
print(n,lo,hi,'slack',lo[0]-np.maximum(abs(lo[1:]),abs(hi[1:])).sum())
den=n*n*Q//4
print(ls.tolist(),hs.tolist(),'denom',den)
lower=F(int(ls[0])-sum(int(max(abs(l),abs(h))) for l,h in zip(ls[1:],hs[1:])),den)
print("exact uniform lower bound =",lower)
if n==2048: assert lower>1

