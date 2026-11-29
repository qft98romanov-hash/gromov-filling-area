from split_active import assess,init
from branch_tree import *
from verify_branch import verify
from optimize_cap import basefile
def seed(c,target,levels):
    m=len(c)+1
    frontier=[([],[])];splits=[];leaves=[]
    with ProcessPoolExecutor(4) as ex:
        for k in range(levels):
            todo=[]
            for (path,cs),(v,pair) in zip(frontier,ex.map(assess,((c,cs) for _,cs in frontier))):
                print('level',k,path,round(v,9),'pair',pair,flush=True)
                if k==0 or v>.99998:
                    splits.append({'path':path,'pair':pair})
                    for j in range(8): todo.append((path+[j],cs+[(*pair,j)]))
                else: 
                    leaves.append((path,cs))
            frontier=todo
        leaves+=frontier
        ws=ex.map(init,((c,cs) for _,cs in leaves))
        dat={'Q':Q,'c':c,'splits':splits,'leaves':[{'path':path,**w} for (path,_),w in zip(leaves,ws)]}
    Path(target).write_text(json.dumps(dat,separators=(',',':')))
    print('seed exact',verify(basefile,target),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='zero':
    from optimize_cap import n
    cc=[0]*n
 else:
    data=json.loads(Path(sys.argv[1]).read_text())
    cc=data.get('c',data.get('column'))
    cc=[int(x*float(sys.argv[2])*Q/data.get('Q',10**12)) for x in cc]
 seed(cc,sys.argv[3],int(sys.argv[4]))
