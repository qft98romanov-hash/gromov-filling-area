import sys,itertools,json,pathlib,subprocess
old=pathlib.Path('../../opt26/report');z=[json.loads((old/f'optimized-L{i}.json').read_text()) for i in range(3)]; full=[-56,-54,-52,-50,-48,-46,-44,-42,-40,-36,-32,-24,-16,-8,0,8,16,24,32,36,40,42,44,46,48,50,52,54,56];typ=sys.argv[1];changes={'full':set(full),'zero':{0},'quarter':{-8,8},'end':{-54,54,-50,50,-42,42,-46,46},'half':{-50,50,-54,54},'old':set(),'center':{-8,0,8}}[typ]
for i in range(3):
 n=z[i]['n'];g=sorted(set(z[i]['grid'])|{v*2**i for v in changes});pathlib.Path(f'{typ}{i}.grid').write_text(json.dumps(g));subprocess.run(['./enum',str(n),str(z[i].get('band',0)),f'{typ}{i}.bin',*map(str,g)],check=True)
