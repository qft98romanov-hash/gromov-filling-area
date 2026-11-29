import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from split_active import init
from verify_branch import verify
from optimize_cap import basefile
def main(src,new,factor):
    dat=json.loads(Path(src).read_text());n=len(dat['c']);Q=dat['Q']
    c=[int(v*factor) for v in dat['c']];dat['c']=c
    splits={tuple(s['path']):s['pair'] for s in dat['splits']};le=dat['leaves']
    states=[[(*splits[tuple(l['path'][:i])],j) for i,j in enumerate(l['path'])] for l in le]
    with ProcessPoolExecutor(4) as ex:
        for l,w in zip(le,ex.map(init,((c,s) for s in states))):l.update(w)
    Path(new).write_text(json.dumps(dat,separators=(',',':')))
    print('rebase',verify(basefile,new),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],float(sys.argv[3]))
