import json,sys
from pathlib import Path
def make(parent,port,target):
    z=json.loads(Path(parent).read_text());p=json.loads(Path(port).read_text())
    xs={tuple(i):r for i,r in p['extra']};hot=set(p['hot']);old=z['leaves'];le=[]
    for i,l in enumerate(old):
        path=l['path']
        if i not in hot:
            _,d,t=p['raw'][i];le.append({'path':path,'d':d,'t':t});continue
        z['splits'].append({'path':path,'pair':[0,len(z['c'])]})
        for j in range(8):
            _,d,t=xs[i,0,j];le.append({'path':path+[j],'d':d,'t':t})
    z['leaves']=le;Path(target).write_text(json.dumps(z,separators=(',',':')))
if __name__=='__main__':make(*sys.argv[1:])
