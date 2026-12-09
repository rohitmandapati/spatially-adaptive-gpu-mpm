import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=Path(__file__).parent
d=json.loads((p/"results.json").read_text())
fig,axes=plt.subplots(2,2,figsize=(10,7))
for ax,(node,base) in zip(axes.flat,[(n,b) for n in ("spark1","spark2") for b in (64,128)]):
 rows=[next(r for r in d["rows"] if r["node"]==node and r["base"]==base and r["variant"]==v) for v in ("baseline",d["variant"])]
 vals=[r["frame_ms"] for r in rows]
 low=[r["frame_ms"]-min(r["trial_frame_ms"]) for r in rows];high=[max(r["trial_frame_ms"])-r["frame_ms"] for r in rows]
 ax.bar(["Upstream",d["label"]],vals,color=["#777777","#277da1"],yerr=[low,high],capsize=4)
 for i,v in enumerate(vals):ax.text(i,v,f"{v:.2f}",ha="center",va="bottom")
 ax.set_ylim(0,max(vals)*1.2);ax.set_ylabel("Stepping time (ms/frame)");ax.set_title(f"{node} · base {base} · {vals[0]/vals[1]:.3f}× speedup");ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
fig.suptitle(d["label"]+" performance on NVIDIA GB10",fontsize=15)
fig.text(.5,.015,"Median of 3 trial means; bars show trial ranges. 40 frames/trial, first 5 excluded.\nSynchronized stepping only; downloads/rendering excluded.",ha="center",fontsize=9)
fig.tight_layout(rect=(0,.065,1,.95))
fig.savefig(p/"performance.png",dpi=160)
fig.savefig(p/"performance.svg")
