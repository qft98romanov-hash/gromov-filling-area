"""Exact, solver-free checker. Run: python3 verify.py CERTIFICATE.json."""
import json
import subprocess
import sys
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path
from geometry import key, setup

BASE=Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run Python without -O: exact assertions are required.")


def verify(path, validated):
    path=path.resolve()
    if path in validated:
        return validated[path]
    data=json.loads(path.read_text())
    grid=list(map(Fraction,data["grid"]))
    n=data["n"]
    N=len(grid)-1
    assert n>=2 and grid[0]==-Fraction(n,2) and grid[-1]==Fraction(n,2)
    assert grid==sorted(set(grid)) and grid==[-x for x in reversed(grid)]
    d=data["denominator"]
    assert isinstance(d,int) and d>0
    nums={}
    for k,a,b,p in data["weights"]:
        assert all(isinstance(i,int) for i in (k,a,b,p)) and 0<p<=d
        assert (k,a,b) not in nums
        nums[k,a,b]=p
    cells,areas=setup(n,grid)
    assert set(nums)<=set(areas)
    action=sum(area*nums.get(index,0) for index,area in areas.items())/d
    assert action==Fraction(data["action"])
    if "parent" in data:
        parent_grid,parent_n,parent_d,parent_nums=verify(BASE/(data["parent"]+".json"),validated)
        assert n==2*parent_n and set(2*x for x in parent_grid)<=set(grid)
        band=Fraction(data["band"])
        threshold=grid[0]+band
        first=grid.index(threshold)
        assert 0<band<Fraction(n,2)
        for k,a,b in areas:
            if min(grid[a],grid[b])<threshold or max(grid[a+1],grid[b+1])>-threshold:
                continue
            num=nums.get((k,a,b),0)
            if k%2:
                assert num==0
            else:
                # The open child interval divided by two lies in one parent interval.
                pa=bisect_right(parent_grid,(grid[a]+grid[a+1])/4)-1
                pb=bisect_right(parent_grid,(grid[b]+grid[b+1])/4)-1
                pp=parent_nums.get(key(parent_n,len(parent_grid)-1,k//2,pa,pb),0)
                assert 2*num*parent_d<=pp*d
    else:
        first=(N+1)//2
    mode={None:0,'cut':1,'triangle':2,'cliques':3}[data.get('mode')]
    lines=[f"{n} {N} {first} {d} {mode}"]
    for k in range(1,n):
        for a in range(N):
            lines.append(" ".join(str(nums.get(cells[(k,a,b)],0)) if (k,a,b) in cells
                                  else "-1" for b in range(N)))
    # Validate every optional allocation directly using the weights of this labelled graph.
    extra=data.get("triangle_exceptions",[])
    assert not extra or mode==2
    lines.append(str(len(extra)))
    for labels,triangles in extra:
        assert len(labels)==n and all(isinstance(a,int) and 0<=a<N for a in labels)
        spent={}
        packed=0
        for i,j,k,amount in triangles:
            assert 0<=i<j<k<n and isinstance(amount,int) and amount>0
            packed+=amount
            for u,v in ((i,j),(j,k),(i,k)):
                spent[u,v]=spent.get((u,v),0)+amount
        for (u,v),cost in spent.items():
            assert cost<=nums.get(cells[v-u,labels[u],labels[v]],0)
        lines.append(" ".join(map(str,labels+[packed])))
    proc=subprocess.run([str(BASE/"verify")],input="\n".join(lines),text=True,check=True,capture_output=True)
    print(f"{path.name}: {len(areas)} classes. {proc.stdout.strip()}")
    print(f" Exact action={action}; exact area lower bound=({action/n**2})*pi^2")
    result=(grid,n,d,nums)
    validated[path]=result
    return result


if __name__=="__main__":
    subprocess.run(["g++","-std=c++17","-O3",str(BASE/"verify.cpp"),"-o",str(BASE/"verify")],check=True)
    verified={}
    for name in sys.argv[1:]:
        verify(Path(name),verified)
