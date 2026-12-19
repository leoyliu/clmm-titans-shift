import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5})
# 96-pair streams, mean over 3 seeds: (forgetting with no shift %, overwrite under conflict %)
main=[("Titans",0.7,49.5,"o","#002060"),("Fast/slow Titans",1.6,51.6,"s","#2B5BAE"),("DeltaNet",12.2,73.3,"D","#C77A1E")]
abl=[("linear",13.7,43.5),("no momentum",0.7,47.2),("linear, no mom.",14.0,43.3),
     ("linear, no mom.,\nnorm. keys",14.2,43.1),("linear, no mom.,\nstep cap ×10",16.6,43.5),("norm. keys",0.7,48.4)]
fig,ax=plt.subplots(figsize=(5.4,3.5))
ax.scatter([a[1] for a in abl],[a[2] for a in abl],s=34,facecolors="white",edgecolors="#7A7A7A",lw=1.1,zorder=3,label="Titans ablations")
for n,x,y,m,c in main:
    ax.scatter([x],[y],s=80,marker=m,color=c,zorder=4,label=n)
ax.annotate("Titans ablations:\nlinear memory adds forgetting,\nbut overwrite stays ~45%",(14.3,43.3),(5.2,36.5),fontsize=7.5,color="#555",
            arrowprops=dict(arrowstyle="-",color="#999",lw=0.7))
ax.annotate("momentum off / norm. keys:\nno change",(0.8,47.6),(3.2,56.5),fontsize=7.5,color="#555",arrowprops=dict(arrowstyle="-",color="#999",lw=0.7))
ax.text(0.5,77.5,"keeps more  →  ← overwrites better",fontsize=1,alpha=0)
ax.set_xlabel("forgetting with no shift, 96 pairs (%)  →  less capacity")
ax.set_ylabel("overwrite: new value returned (%)")
ax.set_xlim(-1,19); ax.set_ylim(33,80)
ax.grid(color="#E6E6E6",lw=0.6); ax.set_axisbelow(True)
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.legend(loc="upper left",frameon=False,fontsize=7.5)
fig.tight_layout(); fig.savefig("capacity_vs_overwrite.pdf"); fig.savefig("capacity_vs_overwrite.png",dpi=220)
