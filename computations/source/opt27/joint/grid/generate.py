from pathlib import Path
root=Path(__file__).resolve().parents[1];s=(root/'highspace.py').read_text();s=s.replace('nv=684;',"raw=Path(__file__).resolve().parent;imap=np.load(raw/'source_indices.npy');nv=len(imap);").replace("here=Path(__file__).resolve().parent;wk=here.parent;","here=Path(__file__).resolve().parents[1];wk=here.parent;").replace("f=np.load(bulk/f'real{lev}.npz')","f=np.load(raw/f'twenty{lev}.npz')");s=s.replace('if len(v)==nv:trials.append(v.copy())','if len(v)==684:trials.append(v[imap])')
a=s.index('V=[]');b=s.index('V.append(x0/np.linalg.norm(x0))',a)
s=s[:a]+'''V=[]
for y in trials:
 for d in ds:
  ks=d.ids[d.den==1];v=np.zeros(nv);v[ks]=y[ks]-x0[ks];l=np.linalg.norm(v)
  if l>1e-8:V.append(v/l)
for j in set(imap[np.unique(imap,return_counts=True)[1]>1]) if False else np.flatnonzero(np.bincount(imap)>1):
 ks=np.flatnonzero(imap==j)
 for k in ks:
  v=np.zeros(nv);v[k]=1.;V.append(v)
''' + s[b:];s=s.replace("ids[ix]])","ids[ix]])");s=s.replace('maxopt=260 if full else 135','maxopt=360 if full else 140');s=s.replace('q[-450:]','q[-700:]').replace('q[:-450],min(max(0,len(q)-450),220)','q[:-700],min(max(0,len(q)-700),320)');s=s.replace("np.savez(dns/(tag+'-best.npz')","np.savez(raw/(tag+'-best.npz')");(root/'grid'/'coarsefit.py').write_text(s)
