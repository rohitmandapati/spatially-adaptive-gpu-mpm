from pathlib import Path
import subprocess,csv,json,time,random
root=Path(__file__).resolve().parent;out=root/'results'
variants={'grid-substep':'grid','tuned-substep':'tuned'}
rng=random.Random(1211)
runs=[]
for profile in [False,True]:
 for trial in range(1,6 if not profile else 4):
  order=list(variants);rng.shuffle(order)
  for name in order:
   tag=f'{name}-{trial}'+('-profile' if profile else '')
   cmd=[str(root/f'build-{variants[name]}/sa_gimp_water'),'--no-frame-graph','--mode','adaptive','--base-res','64','-n','40','--no-render','--csv',str(out/(tag+'.csv'))]+(['--profile'] if profile else [])
   start=time.time()
   with (out/(tag+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
   rows=list(csv.DictReader((out/(tag+'.csv')).open()))
   assert len(rows)==40 and rows[-1]['steps']=='7227' and rows[-1]['particles']=='25298'
   runs.append({'tag':tag,'command':cmd,'start':start,'elapsed':time.time()-start});(out/'control-runs.json').write_text(json.dumps(runs,indent=2))
   print('DONE',tag,flush=True)
print('CONTROLS COMPLETE',flush=True)
