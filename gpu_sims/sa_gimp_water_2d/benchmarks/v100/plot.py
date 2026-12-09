import json,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
data=json.load(open(out/'measurements.json'));D=data['timing'];P=data['phases']
variants=['cpu','gpu','soa','tiling','compact','p2g128','fused','graph','frame','grid','tuned']
labels=['CPU','GPU','+ Particle SoA','+ Tiling','+ Compact G2P','+ P2G 128','+ Fused max','+ Substep graph','+ Frame graph','+ Grid SoA','+ Final tuning']
groups=['P2G','G2P','Grid','Other'];colors=['#2776b8','#ed8b23','#a5afb9','#69aa91']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
xmax=math.ceil(max(D['cpu']['ms']/r['ms'] for r in D.values())/10)*10+3
pmax=math.ceil(max(sum(r.values()) for r in P.values())/10)*10
stages={'cpu':1,'baseline':2,'soa':3,'tiling':4,'compact':6,'fused':7,'frame':9,'grid':10,'final_tuning':11,'results':11}
for stage,n in stages.items():
 fig,axs=plt.subplots(2,1,figsize=(6.2,4.7));fig.subplots_adjust(left=.31,right=.98,top=.94,bottom=.14,hspace=.56)
 ax=axs[0]
 for i,v in enumerate(variants[:n]):
  speed=D['cpu']['ms']/D[v]['ms']
  col='#ed8b23' if (stage=='results' and i==n-1) or (stage=='compact' and v=='p2g128') else '#2776b8' if i==n-1 or (stage=='compact' and v=='compact') else '#a5afb9'
  ax.barh(i,speed,height=.72,color=col);ax.text(speed+xmax*.008,i,f'{speed:.1f}×',va='center',fontsize=10)
 ax.set_yticks(range(n),labels[:n]);ax.set_ylim(n-.45,-.55);ax.set_xlim(0,xmax);ax.set_title('Speedup vs CPU · V100',loc='left',fontsize=14,pad=4);ax.tick_params(labelsize=10);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
 ax=axs[1]
 if n==1:
  val=D['cpu']['ms'];ax.barh(0,val,color='#2776b8',height=.6);ax.text(val*1.015,0,f'{val:.1f}',va='center',fontsize=11);ax.set_xlim(0,val*1.3);ax.set_yticks([0],['CPU']);ax.set_ylim(.7,-.7);ax.set_title('CPU total time per frame',loc='left',fontsize=14,pad=4)
 else:
  vs=variants[1:n];left=[0]*len(vs)
  for g,col in zip(groups,colors):
   vals=[P[v][g] for v in vs];ax.barh(range(len(vs)),vals,left=left,color=col,height=.72,label=g);left=[a+b for a,b in zip(left,vals)]
  ax.set_yticks(range(len(vs)),labels[1:n]);ax.set_ylim(len(vs)-.45,-.55);ax.set_xlim(0,pmax);ax.set_title('GPU phase time per frame',loc='left',fontsize=14,pad=4)
  fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.63,-.01),ncol=4,fontsize=10,frameon=False,columnspacing=.7,handlelength=1)
 ax.set_xlabel('Milliseconds / frame',fontsize=11,labelpad=2);ax.tick_params(labelsize=10);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
 for ext in ['png','svg']:fig.savefig(out/(stage+'.'+ext),dpi=220)
 plt.close(fig)
