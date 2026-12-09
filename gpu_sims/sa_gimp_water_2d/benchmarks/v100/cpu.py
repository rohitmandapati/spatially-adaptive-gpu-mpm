from pathlib import Path
import subprocess,json,csv,statistics,socket,time
root=Path(__file__).resolve().parent;out=root/'results';out.mkdir(exist_ok=True)
(root/'cpu-host.txt').write_text(socket.gethostname()+'\n'+subprocess.check_output(['lscpu'],text=True))
for trial in range(1,6):
 tag=f'cpu-{trial}'
 cmd=[str(root/'build-gpu/sa_gimp_water'),'--cpu-only','--mode','adaptive','--base-res','64','-n','40','--no-render','--csv',str(out/(tag+'.csv'))]
 with (out/(tag+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
 print('DONE',tag,flush=True)
print('CPU COMPLETE',flush=True)
