from pathlib import Path
import csv,statistics,json,math,collections
root=Path(__file__).resolve().parent
variants=['cpu','gpu','soa','tiling','compact','p2g128','fused','graph','frame','grid','tuned','grid-substep','tuned-substep']
groups={'P2G':['ms_p2g'],'G2P':['ms_g2p'],'Grid':['ms_clear_grid','ms_restrict','ms_update_grid','ms_prolong','ms_grid_graph'],'Other':['ms_stable_dt','ms_split','ms_merge','ms_sort']}
d={'timing':{},'phases':{},'endpoints':{},'trace_mismatches':[]};ref=None
for v in variants:
 vals=[];ends=[]
 for f in sorted((root/'results').glob(v+'-[0-9].csv')):
  rows=list(csv.DictReader(f.open()))
  if len(rows)!=40:continue
  col='cpu_ms' if v=='cpu' else 'gpu_ms'
  means=statistics.mean(float(r[col]) for r in rows[5:]);assert math.isfinite(means) and means>0
  vals.append(means);ends.append([int(rows[-1]['steps']),int(rows[-1]['particles'])])
  trace=[(r['steps'],r['particles']) for r in rows]
  if v=='gpu' and ref is None:ref=trace
  if v!='cpu' and ref is not None and trace!=ref:d['trace_mismatches'].append(f.name)
 if vals:
  d['timing'][v]={'ms':statistics.median(vals),'trials':vals};d['endpoints'][v]=ends
  print(v,round(statistics.median(vals),4),[round(t,4) for t in vals],ends[-1])
 profiles=[]
 for f in sorted((root/'results').glob(v+'-*-profile.csv')):
  rows=list(csv.DictReader(f.open()))
  if len(rows)!=40:continue
  profiles.append({g:statistics.mean(sum(float(r.get(c,0)) for c in cols) for r in rows[5:]) for g,cols in groups.items()})
 if profiles:d['phases'][v]={g:statistics.mean(r[g] for r in profiles) for g in groups}
(root/'measurements.json').write_text(json.dumps(d,indent=2)+'\n')
print('TRACE MISMATCHES',d['trace_mismatches'])
