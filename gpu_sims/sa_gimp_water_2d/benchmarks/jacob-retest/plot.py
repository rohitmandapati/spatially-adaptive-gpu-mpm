from pathlib import Path
import csv,json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
s=json.loads((root/'measurements.json').read_text())
rows=list(csv.DictReader((root/'frames.csv').open()))
fig,axes=plt.subplots(1,3,figsize=(15,4.7),layout='constrained')
labels=['Merge keys','Split bookkeeping','Frame bookkeeping','P2G + G2P sizing','Original bundle']
variants=['keys','split','loop','spread','all']
a=s['results'];y=np.arange(len(variants))
for mode,offset,color in [('substep',-.17,'#426caa'),('frame',.17,'#e99238')]:
 base=a['control-'+mode]['median']
 vals=[100*(base/a[v+'-'+mode]['median']-1) for v in variants]
 axes[0].barh(y+offset,vals,.32,color=color,label=mode.capitalize())
axes[0].set_yticks(y,labels);axes[0].invert_yaxis();axes[0].axvline(0,color='#555',lw=.8)
axes[0].set_xlabel('Speedup over control (%)');axes[0].set_title('Individual changes · 3 trials');axes[0].legend(frameon=False,fontsize=9)
b=s['g2p-confirmation'];x=np.arange(2)
for v,offset,color,label in [('control',-.25,'#a6a9ad','Control'),('selected',0,'#426caa','Bookkeeping + keys'),('g2p',.25,'#e99238','Also G2P sizing')]:
 vals=[b[v+'-'+m]['median'] for m in ['substep','frame']]
 errs=np.array([[val-min(b[v+'-'+m]['trials']) for val,m in zip(vals,['substep','frame'])],[max(b[v+'-'+m]['trials'])-val for val,m in zip(vals,['substep','frame'])]])
 axes[1].bar(x+offset,vals,.23,color=color,label=label,yerr=errs,capsize=3)
 for xx,val in zip(x+offset,vals):axes[1].text(xx,val+.15,f'{val:.2f}',ha='center',fontsize=8)
axes[1].set_xticks(x,['Substep','Full frame']);axes[1].set_ylim(0,max(v['median'] for v in b.values())*1.22)
axes[1].set_ylabel('ms / frame');axes[1].set_title('Confirmation · 5 trials');axes[1].legend(frameon=False,fontsize=8,loc='lower left')
for v,color,label in [('control','#777','Control'),('spread','#c65050','Both transfer changes')]:
 values=[]
 for i in range(5,40):
  values.append(statistics.mean(float(r['gpu_ms']) for r in rows if r['batch']=='results' and r['variant']==v and r['graph']=='frame' and r['profile']=='0' and int(r['frame'])==i))
 axes[2].plot(range(5,40),values,color=color,label=label,lw=2)
axes[2].set_xlabel('Simulation frame');axes[2].set_ylabel('ms / frame');axes[2].set_title('Transfer sizing as particles grow');axes[2].legend(frameon=False,fontsize=9)
for ax in axes:
 ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('spark1 · FP64 adaptive base 64 · synchronized stepping, no rendering',fontsize=12)
fig.savefig(root/'performance.svg');fig.savefig(root/'performance.png',dpi=160)
