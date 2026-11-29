from pathlib import Path
p=Path(__file__).resolve().parents[1]/'n16'
s=(p/'train.py').read_text().replace('range(110)','range(210)').replace('ncut,round(time.monotonic()', 'ncut,round(time.monotonic()')
s=s.replace('radius=.004 if it<15 else .010','radius=.0009 if it<15 else .0022')
s=s.replace('if full:\n  value=obj@x/worst;','if full:\n  np.savez(r/(tag+"-raw.npz"),x=x.copy(),area=float(obj@x),**{f"d{d.l}":d.d for d in D})\n  value=obj@x/worst;')
(p/'endrun.py').write_text(s)
