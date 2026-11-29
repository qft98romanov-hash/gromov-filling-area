from torus_opt import *
from concurrent.futures import ProcessPoolExecutor
co=np.array(json.loads(Path('caps/optimized_cap.json').read_text())['c'])/Q
def go(arg):
    i,j,a,count,factor=arg;B=construct(co*factor)
    angle=2*np.pi*a/count
    cut=np.cos(np.pi/count)-1e-12
    obj,v,G=barrier(B,(i,j,np.cos(angle),np.sin(angle),cut),final=1e-7)
    return (i,j,a),obj
if __name__=='__main__':
 import sys
 fac=float(sys.argv[1]);ct=8
 pairs=[(0,56),(0,1),(0,2),(1,55),(2,54),(3,55),(0,13),(3,23),(8,36),(3,8),(9,23),(16,41)]
 with ProcessPoolExecutor(3) as ex:
    ce={}
    for k,val in ex.map(go,((i,j,a,ct,fac) for i,j in pairs for a in range(ct))):
        pair=k[:2];ce.setdefault(pair,[]).append(val)
        if len(ce[pair])==ct:print(pair,min(ce[pair]),max(ce[pair]),np.round(ce[pair],7),flush=True)
