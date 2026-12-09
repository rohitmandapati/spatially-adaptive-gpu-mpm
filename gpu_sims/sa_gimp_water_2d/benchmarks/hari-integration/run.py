import subprocess,pathlib,os
root=pathlib.Path('/home/jrw142/sa-gimp-tests'); out=root/'hari-integration/results';out.mkdir(parents=True,exist_ok=True)
v=root/'hari-integration/validation/validate_gimp'
for mode in ['adaptive','coarse','fine']:
 for flags in ['', 'MPM_TEST_NO_GRAPH','MPM_TEST_NO_FUSED','both']:
  env=os.environ.copy()
  for flag in (['MPM_TEST_NO_GRAPH','MPM_TEST_NO_FUSED'] if flags=='both' else [flags] if flags else []):env[flag]='1'
  tag=f'{mode}-{flags or "all"}'
  with open(out/(tag+'.log'),'w') as f:subprocess.run([str(v),'--mode',mode,'--base','16','--frames','60','--sort','10','--out',str(out/tag)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
  print('PASS validation',tag,flush=True)
clean=root/'clean-benchmark/bundle/builds/sim';old=root/'20261207-01a25210-soa/soa-gb10/builds/sim';screen=root/'20261207-01a25210-aosoa/screen/builds/sim';new=root/'hari-integration/build/sa_gimp_water'
variants={'gpu':(clean/'baseline/sa_gimp_water',[]),'soa':(clean/'soa/sa_gimp_water',[]),'soa-tiling':(old/'soa-tiling/sa_gimp_water',[]),'compact':(screen/'compact-g2p/sa_gimp_water',[]),'all':(clean/'soa-tiling/sa_gimp_water',[]),'fused':(new,['--no-graph']),'graph':(new,[])}
for profile in [False,True]:
 for trial in range(1,4):
  for name,(binary,flags) in variants.items():
   tag=f'{name}-{trial}'+('-profile' if profile else '')
   cmd=[str(binary),'--mode','adaptive','--base-res','64','-n','40','--no-render','--csv',str(out/(tag+'.csv'))]+flags+(['--profile'] if profile else [])
   with open(out/(tag+'.log'),'w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
   print('DONE',tag,flush=True)
print('ALL COMPLETE',flush=True)
