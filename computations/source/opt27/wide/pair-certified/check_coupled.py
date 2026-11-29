"""Rebuild and verify the three-level certificate with interleaved parent budgets.

Run python check_coupled.py in this directory; requires Python, NumPy, and C++.
Every profile, every matrix, the partner norm and the final boundary functional
are reconstructed. No optimizer, matrix cache, or floating-point test is used.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction
from bisect import bisect_right
import json
import subprocess
import numpy as np
from weights import key, geometric_weights
from exact_pairs import score

ROOT = Path(__file__).resolve().parent


def main():
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        exe = tmp/'enum'
        subprocess.run(['c++','-O2',ROOT/'enum.cpp','-o',exe],check=True)
        subprocess.run(['c++','-O3','-shared','-fPIC',ROOT/'fastcheck.cpp','-o',tmp/'libfastcheck.so'],check=True)
        # Importing the existing checker next to the new binary enables its fast path.
        import shutil,sys
        for name in ['verify.py','geom.py','weights.py']:
            shutil.copyfile(ROOT/name,tmp/name)
        sys.path.insert(0,str(tmp))
        from verify import witness
        old = None
        for l,n in enumerate((14,28,56)):
            c = json.loads((ROOT/f'coupled-L{l}.json').read_text())
            g = c['grid']
            assert c['n']==n and c['T']>0 and g==sorted(set(g))==[-v for v in g[::-1]]
            assert g[0]==-4*n and g[-1]==4*n and all(type(t)==int for t in g)
            p = c['p']
            ws,_ = geometric_weights(n,g)
            keys=sorted(ws)
            assert len(p)==len(keys) and all(type(v)==int for v in p)
            lookup={k:i for i,k in enumerate(keys)}
            if l:
                oldg,oldp,oldmap,T=old
                assert c['T']==T and c['band']==2 and set(2*v for v in oldg)<=set(g)
                assert c['joint'] and c['parent']==f'coupled-L{l-1}.json'
                hm=[4*v for v in oldg]
                for ix,(k,a,b) in enumerate(keys):
                    if min(g[a],g[b]) < -4*n+16 or max(g[a+1],g[b+1])>4*n-16:
                        continue
                    if k%2:
                        assert p[ix]==0
                    else:
                        u=bisect_right(hm,g[a]+g[a+1])-1
                        v=bisect_right(hm,g[b]+g[b+1])-1
                        z=oldmap[key(n//2,k//2,u,v,len(oldg)-1)]
                        assert 2*p[ix]==oldp[z]
            old=(g,p,lookup,c['T'])
            labelpath=tmp/f'labels{n}.bin'
            command=[exe,str(n),str(2 if l else 0),labelpath,*map(str,g)]
            subprocess.run(command,check=True,stderr=subprocess.DEVNULL)
            labels=np.fromfile(labelpath,'u1').reshape(-1,n)
            j,k=np.triu_indices(n,1)
            m=len(g)-1
            lut=np.zeros((n,m,m),np.int16)
            for delta in range(1,n):
                for a in range(m):
                    for b in range(m):
                        lut[delta,a,b]=lookup.get(key(n,delta,a,b,m),-1)
            rr=lut[k-j,labels[:,j],labels[:,k]]
            assert rr.min()>=0
            order=np.lexsort(rr.T[::-1])
            assert np.any(rr[order][:-1]!=rr[order][1:],axis=1).all()
            rows=c['d']
            assert len(rows)==len(rr)
            costs=np.zeros(len(rr),np.int64)
            for pattern_ix,row in zip(order,rows):
                assert len(row)==n and all(type(x)==int and x>0 for x in row)
                assert witness(n,rr[pattern_ix],p,row)
                costs[pattern_ix]=sum(row)
            if l==0:
                first,_=score(n,g,labels,costs,None)
                assert first%2==0
            if l==1:
                mid,_=score(n,g,labels,costs,first//2)
            if l==2:
                upper=max(mid,4*int(costs.max()))
                assert upper<=4*c['T']
            rho=Fraction(sum(ws[k]*v for k,v in zip(keys,p)),128*n*n*c['T'])
            assert str(rho)==c['rho']
            print('level',n,'profiles',len(rr),'boundary',rho,flush=True)
        rec=json.loads((ROOT/'record.json').read_text())
        assert rec['bound']==str(rho) and rec['T']==c['T'] and rec['norm4']==upper
        print('verified',rho,'times pi squared')

if __name__=='__main__':
    main()
