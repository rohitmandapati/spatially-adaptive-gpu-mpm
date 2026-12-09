from pathlib import Path
import subprocess,tarfile,tempfile,shutil,json
out=Path(__file__).resolve().parent
repo=Path(__file__).resolve().parents[4]
variants={'gpu':('6298d71',{}),'soa':('0603a34',{}),'tiling':('938f7fb',{'MPM_COMPACT_G2P':'OFF','MPM_P2G_THREADS':'256'}),'compact':('938f7fb',{'MPM_COMPACT_G2P':'ON','MPM_P2G_THREADS':'256'}),'p2g128':('938f7fb',{'MPM_COMPACT_G2P':'ON','MPM_P2G_THREADS':'128'}),'graphs':('3fdec97',{'MPM_GRID_LAYOUT':'AOS'}),'grid':('3fdec97',{'MPM_GRID_LAYOUT':'SOA'}),'tuned':('c75dfdb',{'MPM_GRID_LAYOUT':'SOA'})}
manifest={}
for name,(rev,opts) in variants.items():
 dst=out/'sources'/name;dst.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryFile() as f:
  subprocess.run(['git','archive',rev,'gpu_sims/sa_gimp_water_2d','cpu_sims/sa_gimp_water_2d'],cwd=repo,stdout=f,check=True);f.seek(0)
  with tarfile.open(fileobj=f) as tar:tar.extractall(dst,filter='data')
 shutil.rmtree(dst/'gpu_sims/sa_gimp_water_2d/benchmarks',ignore_errors=True)
 patched=[]
 for f in (dst/'gpu_sims/sa_gimp_water_2d').glob('*'):
  if f.suffix not in ['.cu','.cuh']:continue
  s=f.read_text();n=s.replace('CUDART_VERSION >= 13000','CUDART_VERSION >= 12080')
  if 'cudaGraphAddDependencies(graph, &chooseNode, &loopNode, nullptr, 1)' in n:
   n=n.replace('check(cudaGraphAddDependencies(graph, &chooseNode, &loopNode, nullptr, 1));','''#if CUDART_VERSION >= 13000
  check(cudaGraphAddDependencies(graph, &chooseNode, &loopNode, nullptr, 1));
#else
  check(cudaGraphAddDependencies(graph, &chooseNode, &loopNode, 1));
#endif''')
  n=n.replace('  check(cudaGraphAddNode(node, graph, deps, nullptr, n, &p));', '#if CUDART_VERSION >= 13000\n  check(cudaGraphAddNode(node, graph, deps, nullptr, n, &p));\n#else\n  check(cudaGraphAddNode(node, graph, deps, n, &p));\n#endif')
  if n!=s:f.write_text(n);patched.append(f.name)
 manifest[name]={'commit':subprocess.check_output(['git','rev-parse',rev],cwd=repo,text=True).strip(),'options':opts,'cuda_compatibility_patch':patched}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
