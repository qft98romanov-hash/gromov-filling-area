import numpy as np,sys
p,base,raw,tag=sys.argv[1:];s=np.load(base);t=np.load(raw);base=s['x'];dx=t['x']-base;ds=[s[f'd{i}'] for i in range(3)];dt=[t[f'd{i}'] for i in range(3)];m=np.r_[-1,[np.load(f'{p}{i}.npz')['ids'].max() for i in range(3)]]+1
for i in range(5):
 l=i%3; sl=slice(m[l],m[l+1]);x=base.copy();di=ds.copy()
 if i<3:x[sl]+=dx[sl];di[l]=dt[l]
 else:x[sl]*=1.002
 np.savez(f'{tag}{i}.npz',x=x,**{f'd{j}':D for j,D in enumerate(di)})
