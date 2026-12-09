from pathlib import Path
import subprocess,json
root=Path(__file__).resolve().parent
for name,item in json.loads((root/'manifest.json').read_text()).items():
 with (root/(name+'-build.log')).open('w') as log:
  subprocess.run(['cmake','-S',str(root/'sources'/name/'gpu_sims/sa_gimp_water_2d'),'-B',str(root/('build-'+name)),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_ARCHITECTURES=70','-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc']+['-D'+k+'='+v for k,v in item['options'].items()],stdout=log,stderr=subprocess.STDOUT,check=True)
  subprocess.run(['cmake','--build',str(root/('build-'+name)),'-j2'],stdout=log,stderr=subprocess.STDOUT,check=True)
 print('BUILT',name,flush=True)
for name in ['graphs','grid','tuned']:
 with (root/(name+'-validation-build.log')).open('w') as log:
  subprocess.run(['cmake','-S',str(root/'harness'),'-B',str(root/('validation-'+name)),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_ARCHITECTURES=70','-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DMPM_REPO='+str(root/'sources'/name)]+['-D'+k+'='+v for k,v in json.loads((root/'manifest.json').read_text())[name]['options'].items()],stdout=log,stderr=subprocess.STDOUT,check=True)
  subprocess.run(['cmake','--build',str(root/('validation-'+name)),'-j2'],stdout=log,stderr=subprocess.STDOUT,check=True)
 print('VALIDATION BUILT',name,flush=True)
