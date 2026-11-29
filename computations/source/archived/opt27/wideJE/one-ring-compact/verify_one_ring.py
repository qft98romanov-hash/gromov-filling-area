"""Verify the change to an already verified Tang-grid base calibration.

Usage: python verify_one_ring.py RING_DIR BASE_L2_JSON CAP_JSON
Needs NumPy and a C++ compiler. The phase tree is fully rechecked.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction as F
from bisect import bisect_right
import json,sys,ctypes,subprocess
import numpy as np
from weights import key,geometric_weights
from verify_branch import get_boundary,verify

def calibrated_rows(spec,labels,lookup):
    n=spec['n'];i,j=np.triu_indices(n,1);r=lookup[j-i,labels[:,i],labels[:,j]];assert r.min()>=0
    order=np.lexsort(r.T[::-1]);assert np.any(r[order][:-1]!=r[order][1:],axis=1).all()
    saved=np.array(spec['d'],np.int64);assert saved.shape==(len(labels),n)
    result=np.empty_like(saved);result[order]=saved
    return result

def build_lookup(doc):
    g=doc['grid'];n=doc['n'];m=len(g)-1;keys=sorted(geometric_weights(n,g)[0]);ix={k:i for i,k in enumerate(keys)}
    table=np.zeros((n,m,m),dtype=np.int16)
    for gap in range(1,n):
        for a in range(m):
            for b in range(m):
                table[gap,a,b]=ix.get(key(n,gap,a,b,m),-1)
    return table

def selected_parent_diagonals(rows,childg,parentg,parents,indices):
    m=len(parentg)-1;n=parents.shape[1];pos=np.array(childg)
    transition=np.searchsorted(4*np.array(parentg),pos[1:]+pos[:-1],side='right')-1
    result=np.empty((len(rows),2*n),np.int64)
    for parity in (0,1):
        A=transition[rows[:,parity::2]];best=np.full_like(A,m);choice=np.zeros_like(A)
        z=np.arange(len(rows))
        for j in range(2*n):
            for s in (1,-1):
                perm=(j+s*np.arange(n))%(2*n);idx=perm%n
                candidate=np.where(perm>=n,m-1-A[:,idx],A[:,idx]);col=np.argmax(best!=candidate,axis=1)
                mask=candidate[z,col]<best[z,col];best[mask]=candidate[mask];choice[mask]=idx
        keyidx=[indices[t.tobytes()] for t in best.astype('u1')]
        result[z[:,None],parity+2*choice]=parents[keyidx]
    return result

def verify_ring(directory,base_file,cap_file):
    directory=Path(directory);base_file=Path(base_file);root=Path(__file__).resolve().parent
    base2=json.loads(base_file.read_text());base1=json.loads((base_file.parent/base2['parent']).read_text())
    # The input base chain has its own checker. Only altered profile matrices
    # need new witnesses. Exact enumeration finds all such matrices, including
    # in the extra half-unit strip at level 28.
    with TemporaryDirectory() as folder:
        tmp=Path(folder);exe=tmp/'enum';libpath=tmp/'check.so'
        subprocess.run(['c++','-O3',root/'enum_ticks.cpp','-o',exe],check=True)
        subprocess.run(['c++','-O3','-shared','-fPIC',root/'fastcheck.cpp','-o',libpath],check=True)
        test=ctypes.CDLL(str(libpath)).verify_hermitian;ptr=ctypes.POINTER(ctypes.c_int64);test.argtypes=[ctypes.c_int,ptr,ptr]
        for l,old in ((1,base1),(2,base2)):
            c=json.loads((directory/f'one-L{l}.json').read_text())
            n=c['n'];T=c['T'];g=c['grid'];m=len(g)-1;delta=F(c['delta']);chosen=tuple(c['key28'])
            assert n==old['n']==(28 if l==1 else 56) and g==old['grid'] and T==old['T'] and delta>0
            assert chosen==(7,4,9)
            weights,_=geometric_weights(n,g);keys=sorted(weights);indices={k:j for j,k in enumerate(keys)};p=np.array(old['p'],np.int64)
            msk=np.zeros(len(keys),dtype=bool)
            if l==1:
                assert -4*n+20 in g and min(g[chosen[1]],g[chosen[2]])==-4*n+16
                msk[indices[chosen]]=1;add=delta*T
            else:
                pg=base1['grid'];hm=[4*y for y in pg]
                for k,(gap,a,b) in enumerate(keys):
                    if gap%2 or min(g[a],g[b])<-4*n+16 or max(g[a+1],g[b+1])>4*n-16:
                        continue
                    u=bisect_right(hm,g[a]+g[a+1])-1;v=bisect_right(hm,g[b]+g[b+1])-1
                    msk[k]=key(n//2,gap//2,u,v,len(pg)-1)==chosen
                add=delta*T/2
            assert add.denominator==1 and np.flatnonzero(msk).tolist()==c['changed']
            p[msk]+=add.numerator
            width=20 if l==1 else 16
            assert width==c['band_ticks']
            path=tmp/'labels.bin';subprocess.run([exe,str(n),str(width),path,*map(str,g)],check=True,stderr=subprocess.DEVNULL)
            labels=np.fromfile(path,'u1').reshape(-1,n)
            lookup=np.zeros((n,m,m),np.int16);ii,jj=np.triu_indices(n,1)
            for d in range(1,n):
                for a in range(m):
                    for b in range(m):
                        lookup[d,a,b]=indices.get(key(n,d,a,b,m),-1)
            if l==1:
                parent=json.loads((base_file.parent/base1['parent']).read_text());pg=parent['grid']
                assert base1['T']==parent['T']==T
                parpath=tmp/'parent.bin'
                subprocess.run([exe,'14','0',parpath,*map(str,pg)],check=True,stderr=subprocess.DEVNULL)
                parentlabels=np.fromfile(parpath,'u1').reshape(-1,14)
                parentD=calibrated_rows(parent,parentlabels,build_lookup(parent))
                parentindices={r.tobytes():j for j,r in enumerate(parentlabels)}
                explicit=np.array(g)[labels[:,0]+1]<=-4*n+16
            else:
                explicit=np.ones(len(labels),dtype=bool)
            baseD=calibrated_rows(old,labels[explicit],lookup)
            group=np.cumsum(explicit)-1;off=0
            for start in range(0,len(labels),256):
                b=labels[start:start+256];r=lookup[jj-ii,b[:,ii],b[:,jj]];assert r.min()>=0
                active=np.flatnonzero(msk[r].any(1));ct=len(active)
                if not ct:continue
                pos=start+active;oldmask=explicit[pos];D=np.zeros((ct,n),np.int64)
                D[oldmask]=2*baseD[group[pos[oldmask]]]
                if np.any(~oldmask):
                    assert l==1
                    D[~oldmask]=selected_parent_diagonals(labels[pos[~oldmask]],g,pg,parentD,parentindices)
                assert np.all(D>0) and D.max()<2**52 and np.all(D.sum(1)<=2*T)
                assert abs(p).max()<2**52
                e=np.ascontiguousarray(2*p[r[active]]);dg=np.ascontiguousarray(2*D)
                for w,d in zip(e,dg):assert test(n,w.ctypes.data_as(ptr),d.ctypes.data_as(ptr))
                off+=ct
            rho=F(sum(weights[k]*int(v) for k,v in zip(keys,p)),128*n*n*T)
            assert str(rho)==c['rho']
            print('level',n,'altered canonical cells verified',off,'rho',rho,flush=True)
        _,pure=get_boundary(base_file);lab=[bisect_right(g,4*n-abs(8*i-4))-1 for i in range(n)]
        assert [int(p[indices[key(n,j-i,lab[i],lab[j],m)]]) for i,j in zip(ii,jj)]==pure
        leaves,extra,old_total=verify(base_file,cap_file)
        assert old_total==F(base2['rho'])+extra/(2*n)
        final=rho+extra/(2*n)
        print('phase leaves',leaves,'final',final,'times pi squared',flush=True)
        return final

if __name__=='__main__':verify_ring(*sys.argv[1:])
