"""Export and verify a complete octant tree using exact integer arithmetic."""
from pathlib import Path
from fractions import Fraction
import json,math,sys,hashlib,os
from certify_midpoint import integer_positive
ROOT=Path(__file__).resolve().parents[1]
DIRECTIONS=[(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)]

def verify(doc,progress=True):
    n=doc['n'];m=n+1;q=doc['Q'];den=doc['norm_denominator'];cs=doc['c'];ww=doc['weight_numerators']
    assert n==96 and len(cs)==n and len(ww)==n*(n-1)//2
    assert all(isinstance(v,int) for v in cs+ww)
    splits={tuple(s['path']):tuple(s['pair']) for s in doc['splits']}
    leaves={tuple(s['path']):s for s in doc['leaves']}
    assert len(splits)==len(doc['splits']) and len(leaves)==len(doc['leaves'])
    assert not (splits.keys()&leaves.keys())
    # cos(pi/8)>923/1000 and sqrt(2)cos(pi/8)>1306/1000,
    # certified from sqrt(2)>1414/1000 and the half-angle identity.
    assert 1414**2<2*1000**2
    assert Fraction(923,1000)**2<(2+Fraction(1414,1000))/4
    assert Fraction(1306,1000)**2<(2+Fraction(1414,1000))/2
    use128=os.environ.get('PHASE_INT128')=='1' and q%den==0
    native_name='phase_int128.so' if use128 else 'phase_integer.so'
    native=os.environ.get('PHASE_NATIVE')=='1' and (ROOT/'enhancement'/native_name).exists()
    native_rows=[]
    pending=[()];seen=set();count=0;maxbudget=Fraction(0);minpivot=None
    while pending:
        path=pending.pop();assert path not in seen;seen.add(path)
        if path in splits:
            i,j=splits[path];assert 0<=i<j<m
            pending.extend(path+(a,) for a in range(8));continue
        assert path in leaves,('uncovered',path)
        le=leaves[path];ds=le['d'];ts=le['t']
        assert len(ds)==m and len(ts)==len(path)
        assert all(isinstance(x,int) and x>=0 for x in ds+ts)
        cells=[(*splits[path[:k]],a) for k,a in enumerate(path)]
        budget=Fraction(sum(ds),q)
        for (_,_,a),t in zip(cells,ts):
            x,y=DIRECTIONS[a];cut=1306 if x and y else 923
            budget-=Fraction(t*cut,1000*q)
        assert budget<=1,('budget',path,str(budget))
        maxbudget=max(maxbudget,budget)
        re=[[0]*m for _ in range(m)];im=[[0]*m for _ in range(m)]
        factor=1 if use128 else den
        for i in range(m):re[i][i]=2*factor*ds[i]
        p=0
        for i in range(n):
            for j in range(i+1,n):im[j][i]=-(q//den if use128 else q)*ww[p];p+=1
            im[n][i]=factor*cs[i]
        for (i,j,a),t in zip(cells,ts):
            x,y=DIRECTIONS[a]
            re[j][i]-=factor*t*x;im[j][i]+=factor*t*y
        if native:
            native_rows.append((ds,ts,cells))
        if not native or count<16:
            ok,pivs,details=integer_positive(re,im)
            assert ok,('positivity',path,details)
            pmin=min(pivs);minpivot=pmin if minpivot is None else min(minpivot,pmin)
        count+=1
        if progress and count%500==0:print('verified leaves',count,flush=True)
    assert seen==splits.keys()|leaves.keys()
    if native:
        import ctypes,numpy as np,time
        stride=max(1,max(len(r[1]) for r in native_rows));cnt=len(native_rows)
        dd=np.array([r[0] for r in native_rows],dtype=np.int64)
        tt=np.zeros((cnt,stride),dtype=np.int64);cl=np.zeros((cnt,stride,3),dtype=np.int32)
        depths=np.array([len(r[1]) for r in native_rows],dtype=np.int32)
        for i,(_,ts,cells) in enumerate(native_rows):
            tt[i,:len(ts)]=ts
            if cells:cl[i,:len(cells)]=cells
        wi=np.array(ww,dtype=np.int64);ci=np.array(cs,dtype=np.int64);out=np.zeros(cnt,dtype=np.uint8)
        lib=ctypes.CDLL(str(ROOT/'enhancement'/native_name));fn=lib.verify_phase_batch
        p=ctypes.c_void_p
        fn.argtypes=[p,p,p,p,p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,p]
        t0=time.time();print(native_name,'exact batch',cnt,'leaves',flush=True)
        fn(wi.ctypes.data,ci.ctypes.data,dd.ctypes.data,tt.ctypes.data,cl.ctypes.data,depths.ctypes.data,cnt,stride,q,den,int(os.environ.get('PHASE_WORKERS','4')),out.ctypes.data)
        assert np.all(out==1),('native failed indices',np.flatnonzero(out!=1).tolist())
        print(native_name,'exact batch passed',time.time()-t0,'seconds',flush=True)
    score=Fraction(sum(cs)-2*cs[0],q);gain=score/(2*n);total=Fraction(2395288871,3855931392)+gain
    return {'passed':True,'leaves':count,'splits':len(splits),'max_depth':max(map(len,leaves)),
      'max_conditional_budget':str(maxbudget),'min_checked_pivot':minpivot if not native else None,
      'integer_method':native_name+' rounded Schur; first 16 leaves also standard Python' if native else 'standard Python rounded Schur', 'score':str(score),
      'gain_pi_squared':str(gain),'bound_pi_squared':str(total),
      'gain_decimal':float(gain)*math.pi**2,'bound_decimal':float(total)*math.pi**2}

def create(path):
    data=json.loads(Path(path).read_text());assert not data['unresolved']
    base=json.loads(Path(data.get('column_certificate',ROOT/'enhancement/midpoint_certificate.json')).read_text())
    factor=Fraction(str(data['factor']));q=base['Q']*factor.denominator
    quantized=os.environ.get('PHASE_QUANTIZED')=='1'
    if quantized:q=base['norm_denominator']*2**24
    cc=[round(Fraction(a,base['Q'])*factor*q) for a in base['c']]
    doc={'schema':'phase-midpoint-v1','n':96,'Q':q,'norm_denominator':base['norm_denominator'],
      'source_commit':base['source_commit'],'source_profile':base['source_profile'],
      'weight_numerators':base['weight_numerators'],'c':cc,
      'ray_scale':str(factor),'splits':[{k:s[k] for k in ('path','pair')} for s in data['splits']], 'leaves':[]}
    for leaf in data['leaves']:
        doc['leaves'].append({'path':leaf['path'],
          'd':[math.ceil((d+(1e-9 if quantized else 2e-11))*q) for d in leaf['d']],
          't':[max(0,round(t*q)) for t in leaf['t']]})
    out=verify(doc)
    label='' if Path(data.get('column_certificate','midpoint_certificate.json')).stem=='midpoint_certificate' else '_'+Path(data['column_certificate']).stem
    target=ROOT/f'enhancement/phase_certificate{label}_{float(factor):g}{"_q" if quantized else ""}.json'
    target.write_text(json.dumps(doc,separators=(',',':'))+'\n')
    out['certificate_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_name(target.stem+'_checked.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='verify':
        print(json.dumps(verify(json.loads(Path(sys.argv[2]).read_text())),indent=2))
    else:create(sys.argv[1])
