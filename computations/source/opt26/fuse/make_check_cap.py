from pathlib import Path
p=Path('check_dual.py').read_text().replace('from itertools import combinations','from itertools import combinations\nfrom bisect import bisect_right\nfrom weights import key, geometric_weights' if False else 'from itertools import combinations\nfrom bisect import bisect_right').replace('from geom import levels, profiles','from geom import levels, profiles\nfrom weights import key, geometric_weights')
start=p.index('    # Unit-phase samples')
p=p[:start]+'''    # Add all 56 unrestricted signed coefficients W[i,*] in the endpoint cell.
    # The convention for the cap column is W[i,*]=-c_i.
    grid = parent['grid']
    key_ids = {k: j for j,k in enumerate(sorted(geometric_weights(n,grid)[0]))}
    label = [bisect_right(grid,4*n-abs(8*i-4))-1 for i in range(n)]
    row = []
    for i,j in combinations(range(n+1),2):
        if j == n:
            row.append(len(mapping)+i)
        else:
            row.append(key_ids[key(n,j-i,label[i],label[j],len(grid)-1)])
    extension = [(variables+i,1) for i in range(n)]
    all_levels.append((n+1, [row], mapping+extension))
    objective += [Fraction(1 if i==0 else -1,2*n) for i in range(n)]
    variables += n
''' +p[start:]
Path('check_cap_dual.py').write_text(p)
