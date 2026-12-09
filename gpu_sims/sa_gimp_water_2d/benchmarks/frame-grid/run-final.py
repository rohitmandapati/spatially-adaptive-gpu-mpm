import subprocess,pathlib,os
root=pathlib.Path('/home/jrw142/sa-gimp-tests');work=root/'frame-grid';out=work/'results-verified';out.mkdir(parents=True,exist_ok=True)
for layout in ['AOS','SOA']:
 for tool in ['memcheck','synccheck']:
  with open(out/(layout+'-'+tool+'.log'),'w') as f:subprocess.run(['/usr/local/cuda/bin/compute-sanitizer','--tool',tool,'--error-exitcode','42',str(work/f'validation-{layout}/validate_gimp'),'--mode','adaptive','--base','16','--frames','1','--out',str(out/(layout+'-'+tool))],env={**os.environ, **({'MPM_TEST_NO_FRAME':'1'} if tool=='synccheck' else {})},stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
  print('PASS',layout,tool,flush=True)
for layout in ['AOS','SOA']:
 v=work/f'validation-{layout}/validate_gimp'
 for mode in ['adaptive','coarse','fine']:
  for flags in ['', 'MPM_TEST_NO_GRAPH','MPM_TEST_NO_FUSED','both']:
   env=os.environ.copy()
   for flag in (['MPM_TEST_NO_GRAPH','MPM_TEST_NO_FUSED'] if flags=='both' else [flags] if flags else []):env[flag]='1'
   tag=f'{layout}-{mode}-{flags or "all"}'
   with open(out/(tag+'.log'),'w') as f:subprocess.run([str(v),'--mode',mode,'--base','16','--frames','60','--sort','10','--out',str(out/tag)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
   print('PASS',tag,flush=True)
 with open(out/f'{layout}-adaptive32.log','w') as f:subprocess.run([str(v),'--mode','adaptive','--base','32','--frames','60','--sort','0','--out',str(out/f'{layout}-adaptive32')],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
 print('PASS',layout,'adaptive32 no-sort',flush=True)
old=root/'full-step-graph/build/sa_gimp_water';aos=work/'build-AOS/sa_gimp_water';soa=work/'build-SOA/sa_gimp_water'
variants={'ours':(old,[]),'control':(aos,['--no-frame-graph']),'frame':(aos,['--frame-graph']),'grid':(soa,['--no-frame-graph']),'both':(soa,['--frame-graph'])}
for profile in [False,True]:
 for trial in range(1,4):
  for name,(binary,flags) in variants.items():
   tag=f'{name}-{trial}'+('-profile' if profile else '')
   cmd=[str(binary),'--mode','adaptive','--base-res','64','-n','40','--no-render','--csv',str(out/(tag+'.csv'))]+flags+(['--profile'] if profile else [])
   with open(out/(tag+'.log'),'w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
   print('DONE',tag,flush=True)
print('ALL COMPLETE',flush=True)
