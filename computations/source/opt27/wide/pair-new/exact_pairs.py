"""Exact maximal partner budgets; one canonical matrix per raw enumeration label.
The only geometric input is lex-canonical bin labels of the complete parents.
Integer endpoint comparisons test existence of two interleaving open cells.
"""
from pathlib import Path
import json
import numpy as np

def score(n, grid, labels, costs, child_inner):
    # Use doubled integer distances: adjacent new marks are four old grid ticks apart.
    g=np.asarray(grid);labels=np.asarray(labels);m=len(g)-1;lim=4*n-8
    contained=((g[labels]<lim)&(g[labels+1]>-lim)).all(1)
    ix=np.flatnonzero(contained);L=labels[ix];K=len(L);B=(K+7)//8;full=(1<<K)-1
    # For each label and odd anchor build a binary set of admissible partner indices;
    # sorting by descending cost allows the largest admissible budget to be read from the first set bit.
    order=np.argsort(-np.array(costs,dtype='int64')[ix],kind='stable'); L=L[order];ix=ix[order];v=np.asarray(costs,dtype='int64')[ix]
    W=[]
    for j in range(n):
        masks=[int.from_bytes(np.packbits(L[:,j]==s,bitorder='little').tobytes(),'little') for s in range(m)];table={}
        for low in range(m):
            a=0
            for high in range(low,m):
                a|=masks[high];table[low*(m+1)+high]=a
        W.append(table)
    pos=np.arange(2*n);dist=abs(2*pos[:,None]-2*pos[None,:]-1);dist=4*np.minimum(dist,4*n-dist)
    cyc=np.concatenate([L,m-1-L],axis=1);lo=np.array([np.max(g[cyc]-dist[:,j],axis=1) for j in range(2*n)]).T;hi=np.array([np.min(g[cyc+1]+dist[:,j],axis=1) for j in range(2*n)]).T
    a=np.searchsorted(g,np.maximum(lo,-lim),side='right')-1;b=np.searchsorted(g,np.minimum(hi,lim),side='left')-1;exp=a*(m+1)+b
    core=((lo<4*n-16)&(hi>-(4*n-16))).all(1) if child_inner is not None else None
    steps=list(dict.fromkeys([0,n//2,n//4,3*n//4]+list(range(1,n))));tab=np.array([(j+sg*np.arange(n))%(2*n) for j in range(2*n) for sg in (1,-1)])[:,steps];W2=[W[j] for j in steps]
    # Return in half-units, so arithmetic of the mixed hierarchy stays integral.
    # Relative to costs' units, child_inner has 2* units. Return 4*.
    bound=0 if child_inner is None else 2*int(child_inner);hit=None
    for i,s in enumerate(exp):
        if 2*(int(v[i])+int(v[0]))<=bound:break
        idx=K
        for row in s[tab].tolist():
            z=W2[0].get(row[0],0)
            if z:
                for a,c in zip(row[1:],W2[1:]):
                    z&=c.get(a,0)
                    if not z:break
                if z:idx=min(idx,(z&-z).bit_length()-1)
            if idx==0:break
        val=0 if idx==K else 2*(int(v[i])+int(v[idx]));j=None if idx==K else int(ix[idx]);
        if child_inner is not None and core[i] and 2*int(v[i])+int(child_inner)>val:
            val=2*int(v[i])+int(child_inner);j='inherited'
        if val>bound:bound=val;hit=int(ix[i]),j
    return bound,hit
