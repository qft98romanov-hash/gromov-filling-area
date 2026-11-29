from pathlib import Path
s=Path('refine.py').read_text();s=s.replace('lim=.00010','lim=.000035');s=s.replace('q.use=np.ones(q.M,dtype=bool);q.sel_count=0','q.use=np.ones(q.M,dtype=bool);q.sel_count=0');s=s.replace('def add(rows):','def add(rows,rhs=None):').replace('np.ones(l),A.nnz','(np.ones(l) if rhs is None else rhs),A.nnz');s=s.replace('best=0;center=', '''store=[[] for q in D];wsave=[[] for q in D];rowtotal=0
for l,q in enumerate(D):
 path=Path(f'cut-{typ}-{l}.npz');
 if not path.exists():continue
 old=np.load(path);iv=old['vec'];ix=old['row'];add(cut(q,ix,iv*np.sqrt(q.d[ix])), np.sum(abs(iv)**2*q.d[ix],axis=1));store[l].append(ix);wsave[l].append(iv);rowtotal+=len(ix)
print('warm cuts',rowtotal,flush=True)
best=0;center=''');s=s.replace('for q in D:\n        goodmask','for l,q in enumerate(D):\n        goodmask');s=s.replace('full=(it%12==0)','full=(it%14==0)');s=s.replace('norms>.9990','norms>.99965').replace('n>.9995','n>.99975');s=s.replace('threshold=.9994 if it==0','threshold=.99965 if it==0');s=s.replace('if len(ids0)>190:', 'if len(ids0)>260:').replace('order[-140:],order[:-140:max(1,(len(order)-140)//50)]','order[-180:],order[:-180:max(1,(len(order)-180)//80)]');s=s.replace('data.append(a)','data.append(a);store[l].append(ids);wsave[l].append(vec*q.sq[ids])');s=s.replace('obj@xc/max(worst,1.)','obj@xc/worst').replace('bestx=xc/max(worst,1.)','bestx=xc/worst');s=s.replace('    if it in (6,14,25,40,57,76,95,120,145):', '''    if it%8==0:
        for l,q in enumerate(D):
            if not store[l]:continue
            path=Path(f'cut-{typ}-{l}.npz');tmp=Path(str(path)+'.tmp.npz');np.savez(tmp,row=np.concatenate(store[l]),vec=np.concatenate(wsave[l]));tmp.replace(path)
    if (Path(tag+'.stop').exists() and it>=1):break
    if it in (7,16,25,40,57,76,95,120,145):''');s=s.replace('lim*1.4','lim*1.5');s=s.replace('blend=.55 if it%4==2 else .85','blend=.25 if it%5==0 else .55 if it%4==2 else .85');Path('fast.py').write_text(s)
