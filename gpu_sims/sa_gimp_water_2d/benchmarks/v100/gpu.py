from pathlib import Path
import subprocess,os,json,csv,random,time,socket,math
root=Path(__file__).resolve().parent;out=root/'results';out.mkdir(exist_ok=True)
variants={'gpu':('gpu',[]),'soa':('soa',[]),'tiling':('tiling',[]),'compact':('compact',[]),'p2g128':('p2g128',[]),'fused':('graphs',['--no-graph']),'graph':('graphs',['--no-frame-graph']),'frame':('graphs',['--frame-graph']),'grid':('grid',['--frame-graph']),'tuned':('tuned',['--frame-graph'])}
(root/'gpu-host.txt').write_text(socket.gethostname()+'\n'+subprocess.check_output(['nvidia-smi'],text=True))
# Exercise actual conditional graphs before starting the timing matrix.
for name in ['graphs','tuned']:
 cmd=[str(root/f'build-{name}/sa_gimp_water'),'--frame-graph','--no-render','--base-res','64','-n','2']
 with (out/f'{name}-smoke.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=60)
 print('PASS full-frame smoke',name,flush=True)
rng=random.Random(1210);runs=[]
for profile in [False,True]:
 for trial in range(1,6 if not profile else 4):
  order=list(variants);rng.shuffle(order)
  for name in order:
   binary,flags=variants[name];tag=f'{name}-{trial}'+('-profile' if profile else '')
   cmd=[str(root/f'build-{binary}/sa_gimp_water'),'--mode','adaptive','--base-res','64','-n','40','--no-render','--csv',str(out/(tag+'.csv'))]+flags+(['--profile'] if profile else [])
   start=time.time()
   with (out/(tag+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
   rows=list(csv.DictReader((out/(tag+'.csv')).open()))
   assert len(rows)==40 and all(math.isfinite(float(r['gpu_ms'])) and float(r['gpu_ms'])>0 for r in rows),tag
   runs.append({'tag':tag,'command':cmd,'start':start,'elapsed':time.time()-start,'end_steps':rows[-1]['steps'],'end_particles':rows[-1]['particles']})
   (out/'runs.json').write_text(json.dumps(runs,indent=2))
   print('DONE',tag,rows[-1]['steps'],rows[-1]['particles'],flush=True)
# Validate both pre-tuning grid layouts and the final combined implementation.
vout=root/'validation-results';vout.mkdir(exist_ok=True)
for name in ['graphs','grid','tuned']:
 configs=[('adaptive','frame',16,10),('adaptive','substep',16,10)]
 if name=='tuned':
  configs=[(m,option,16,10) for m in ['adaptive','coarse','fine'] for option in ['frame','substep','eager','unfused']]+[('adaptive','frame',32,0),('adaptive','substep',32,0)]
 for mode,option,base,sort in configs:
  env=os.environ.copy()
  if option=='substep':env['MPM_TEST_NO_FRAME']='1'
  if option=='eager':env['MPM_TEST_NO_GRAPH']='1'
  if option=='unfused':env['MPM_TEST_NO_FUSED']='1'
  tag=f'{name}-{mode}-{option}-{base}'
  cmd=[str(root/f'validation-{name}/validate_gimp'),'--mode',mode,'--base',str(base),'--frames','60','--sort',str(sort),'--out',str(vout/tag)]
  with (vout/(tag+'.log')).open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
  print('PASS',tag,flush=True)
for tool,mode in [('memcheck','frame'),('memcheck','substep'),('synccheck','substep'),('synccheck','frame')]:
 env=os.environ.copy()
 if mode=='substep':env['MPM_TEST_NO_FRAME']='1'
 tag=f'{tool}-{mode}'
 cmd=['/usr/local/cuda/bin/compute-sanitizer','--tool',tool,'--error-exitcode','42',str(root/'validation-tuned/validate_gimp'),'--mode','adaptive','--base','16','--frames','1','--out',str(vout/tag)]
 with (vout/(tag+'.log')).open('w') as f:r=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180)
 print('SANITIZER',tag,'EXIT',r.returncode,flush=True)
 if r.returncode and tag!='synccheck-frame':raise RuntimeError(tag)
print('ALL GPU RUNS COMPLETE',flush=True)
