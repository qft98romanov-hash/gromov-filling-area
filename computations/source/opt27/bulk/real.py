import sys,subprocess,json,pathlib
sys.path.insert(0,'../../opt26/fuse/oriented');from weights import grids
for l,(n,g) in enumerate(grids()):
 pathlib.Path(f'real{l}.grid').write_text(json.dumps(g));subprocess.run(['./enum',str(n),'0' if l==0 else '2',f'real{l}.bin',*map(str,g)],check=True)
