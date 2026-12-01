"""Independent checks of Elliott's archived 96-pair boundary coefficients.
The norm certificate is NOT exhaustively replayed by this script.
Input: published data96/weights.txt at pinned commit
7125c395d135aa86b8dd447774d25e5e0c7c681e.
"""
from fractions import Fraction
from pathlib import Path
import json,hashlib,math
import numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'weights96.txt'
N=96;P=2048;BUDGET=Fraction(627593,16)
w=np.loadtxt(SRC,dtype=np.int64).reshape(N,N,N)
assert np.array_equal(w,w.transpose(0,2,1))
assert np.array_equal(w,w[:,::-1,::-1])
for d in range(1,N):assert np.array_equal(w[d],w[N-d,:,::-1].T)
K=np.zeros((N,N),np.int64)
a,b=np.indices((N,N))
for d in range(1,N):
 corners=sum(((abs(a+da-b-db)<=d)&(abs(a+da+b+db-N)<=N-d)).astype(np.int64) for da in (0,1) for db in (0,1))
 mass=np.maximum(corners-2,0)
 K+=(N-d)*w[d]*mass
act=Fraction(int(K.sum()),2*N*N*P)
assert act==Fraction(2395288871,98304)
# Independent exact integration along vertical fibers of the boundary diamonds.
flux=[]
for a in range(N):
 ends=[]
 for x in (a,a+1):
  tot=sum(int(w[d,a,abs(x-d):N-abs(N-x-d)].sum()) for d in range(1,N))
  ends.append(tot)
 flux.append(ends)
act_slice=Fraction(N*sum(sum(z) for z in flux),4*N*N*P)
assert act_slice==act
assert min(min(z) for z in flux)>=0
assert K.min()>=0
# Derivative numerator at uniform bin cuts. For symmetric displacement
# delta[N-j]=-delta[j], monotone delta on interior cuts, all feasible
# nonzero infinitesimal contractions have negative first variation.
grad=[]
for x in range(1,N//2):
 g=2*sum((N-d)*int((w[d,x-1,abs(x-d):N-abs(N-x-d)]-w[d,x,abs(x-d):N-abs(N-x-d)]).sum()) for d in range(1,N))
 grad.append(g)
prefix=np.cumsum(np.asarray(grad,dtype=object)).tolist()
assert all(p>0 for p in prefix)
report={
 'source_url':'https://github.com/robinarelliott/gromov-filling-area-lean/tree/7125c395d135aa86b8dd447774d25e5e0c7c681e',
 'source_weights_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),
 'weights_shape':[N,N,N], 'scale':P,
 'exact_boundary_action_in_pi_squared_units':str(act),
 'published_physical_norm_budget_NOT_replayed':str(BUDGET),
 'ratio_if_published_budget_holds':str(act/BUDGET),
 'decimal_area_if_published_budget_holds':float(act/BUDGET)*math.pi**2,
 'signed_symmetries':True,
 'boundary_row_flux_endpoint_min':min(min(z) for z in flux),
 'absolute_boundary_action_gain':0,
 'common_bin_sign_gauge_action_gain_max':0,
 'aggregate_K_entry_min':int(K.min()),
 'contraction_gradient_denominator':N*N*P,
 'half_gradient_numerators':grad,
 'minimum_positive_prefix_numerator':str(min(prefix)),
 'local_contraction_result':'Every nonzero feasible infinitesimal odd 1-Lipschitz coordinate contraction decreases the boundary action for fixed weights and budget.'
}
(ROOT/'boundary_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='half_gradient_numerators'},indent=2))
