"""Exact arithmetic using only Tang's decimal/integer data in (5.3)-(5.11).
No external supplement is read and no certificate matrices are verified.
"""
from fractions import Fraction as F
from math import lcm
import json

mu = (F(23108519759,10**12),F(976891480241,10**12))
T = ((100000344,1250009954439084,31251408412709010636800),
     (100001194,5000141045182364,125100260860029607051264))
K = ((100000000,1250004300000000,31250248860977100000000),
     (100000000,5000059700000000,125003526129559100000000))
U = F(29105746733301339862378571909389256115943629230830527422027,
      29128486995944537460708185972236383400000000000000000000000)
actions = (F(76814122456010519630747,125005633650836042547200),
           F(2151061404035391032035211,3502807304080828997435392))
rho = F(2003451650178971284257400112098931034076276719384090896484375,
        3259843634129750064586400053851596684985686473853019071267024)
assert sum(mu)==1
assert sum(w*a for w,a in zip(mu,actions))/U==rho
res={}
for index,n in enumerate((14,28,56)):
    c=list(mu)
    for a in range(2):
        for j in range(index+1,3):
            c[a]*=F(K[a][j],T[a][j])
    D=lcm(*((c[a]/T[a][index]).denominator for a in range(2)))
    remainder=(D*U)%1
    assert remainder!=0
    res[n]={"D":str(D),"frac(D*U)":str(remainder),"U-floor(D*U)/D":str(remainder/D)}
print(json.dumps(res,indent=2))
