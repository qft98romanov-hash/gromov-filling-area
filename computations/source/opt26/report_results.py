from pathlib import Path
from fractions import Fraction as F
import json,sys,math
p=Path(__file__).resolve().parent/'report';sys.path.insert(0,str(p));from verify_branch import verify
cnt,extra,lo=verify(p/'optimized-L2.json',p/'lower_cap.json'); base=F(json.loads((p/'optimized-L2.json').read_text())['rho']);up,uc=(F(json.loads((p/(name+'.json')).read_text())['exact']) for name in ('upper312','upper368'))
previous=F(343228602407017393709,560036799000000000000);tang=F(2003451650178971284257400112098931034076276719384090896484375,3259843634129750064586400053851596684985686473853019071267024)
vals=dict(lower=lo,base=base,cap_gain=lo-base,previous=previous,upper312=up,upper368=uc,upper_tree=uc+F(1,112),tang=tang)
res={k:str(v) for k,v in vals.items()};res['sectors']=cnt;res['dual_rows']=[len(json.loads((p/(x+'.json')).read_text())['rows']) for x in ('upper312','upper368')];(p/'results.json').write_text(json.dumps(res,indent=2)+'\n');
for k,v in vals.items():print(k,v,float(v)*math.pi**2)
print('gain',float(lo-previous)*math.pi**2,'tang-gap',float(tang-lo)*math.pi**2)
