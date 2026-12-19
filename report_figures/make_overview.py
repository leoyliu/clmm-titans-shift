import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8})
NAVY="#002060"; BLUE="#2B5BAE"; LBLUE="#DCE8FB"; OR="#C77A1E"; LOR="#F6E3CC"; GR="#9C9C9C"; LGR="#EEEEEE"
fig=plt.figure(figsize=(7.0,3.3)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,140); ax.set_ylim(0,66); ax.axis("off")
def box(x,y,w,h,fc,ec="none",lw=0.8,r=1.2,**k):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw,**k))
def txt(x,y,s,**k): ax.text(x,y,s,ha=k.pop("ha","center"),va=k.pop("va","center"),**k)
def arrow(x0,y0,x1,y1,c="#444",lw=0.8):
    ax.annotate("",(x1,y1),(x0,y0),arrowprops=dict(arrowstyle="-|>",color=c,lw=lw,shrinkA=0,shrinkB=0,mutation_scale=7))
for x,s in [(1,"(a) Test stream"),(60,"(b) Model"),(101,"(c) Metrics")]:
    txt(x,63,s,ha="left",fontsize=9,fontweight="bold",color=NAVY)
# ---- (a)
xs=[1,14.5,28,41.5]; lab=["A","B","A","B"]
for idx,(x,l) in enumerate(zip(xs,lab)):
    sh=l=="B"; last=idx==3
    box(x,48,12,9,LOR if sh else LBLUE,ec=OR if sh else BLUE,ls="--" if last else "-",alpha=0.55 if last else 1)
    txt(x+6,54.3,l,fontweight="bold",fontsize=9,color=OR if sh else NAVY)
    txt(x+6,50.7,"k v k v …",color="#333",fontsize=7)
    arrow(x+12,47.5,x+12,43.8,c=GR)
txt(28,41.6,"after each phase: ask about every phase so far",fontsize=7,color="#444")
txt(28,37.6,"48 pairs: A B A (3×16)   96 pairs: A B A B (4×24)",fontsize=6.8,color="#444")
rows=[("Shift in B","keys","values"),("none (control)","same kind","same kind"),("covariate","new kind","same kind"),
      ("label","same kind","new kind"),("domain","new kind","new kind"),("conflict","old keys","new values")]
for i,(a,b,c) in enumerate(rows):
    yy=32.5-i*4.6; hd=i==0; cf=a=="conflict"
    if hd: box(1,yy-2,54,4,"#E4E4E4",r=0.6)
    if cf: box(1,yy-2,54,4,LOR,r=0.6)
    fw="bold" if hd or cf else "normal"
    txt(2.5,yy,a,ha="left",fontweight=fw,color=OR if cf else "#222")
    txt(31,yy,b,fontweight="bold" if hd else "normal"); txt(47,yy,c,fontweight="bold" if hd else "normal")
txt(1,3.2,"Ordinary shifts change no stored fact;\nconflict changes a fact the memory already holds.",ha="left",fontsize=6.8,color="#555",linespacing=1.1)
# ---- (b)
mx=61; w=35; cxm=mx+w/2
def layer(y,s,fc,ec,h=4.8,bold=False):
    box(mx,y,w,h,fc,ec=ec); txt(cxm,y+h/2,s,fontweight="bold" if bold else "normal")
layer(55,"Embedding",LGR,GR)
box(mx-1.5,14.5,w+3,37.5,"none",ec=NAVY,lw=0.9,r=1.5,ls="--"); txt(mx-2.3,33,"× 2",fontsize=8,color=NAVY,ha="right",fontweight="bold")
layer(44.5,"Memory layer (swapped)",LBLUE,BLUE,bold=True)
mems=[("Titans","2-layer MLP memory + momentum"),("Fast/slow Titans","two Titans memories + gate"),("DeltaNet","matrix, delta rule")]
box(mx,22,w,21.5,"white",ec=BLUE,lw=0.5,r=0.8)
for i,(n,d) in enumerate(mems):
    yy=40.2-i*6.6
    txt(mx+1.5,yy,n,ha="left",fontweight="bold",fontsize=7.4,color=BLUE)
    txt(mx+1.5,yy-2.8,d,ha="left",fontsize=6.4,color="#333")
layer(16.5,"MLP",LGR,GR)
layer(6.5,"Output: predict the value",LGR,GR)
arrow(cxm,55,cxm,49.4); arrow(cxm,16.5,cxm,11.4)
txt(cxm,2.3,"Trained once without shift, then frozen",fontsize=6.6,color="#555")
# ---- (c)
cx=101; cs=5.6; top=55.5
for i in range(3):
    for j in range(i+1):
        fc=BLUE if i==j else "#AFC3E6"
        ax.add_patch(Rectangle((cx+8+j*cs,top-(i+1)*cs),cs,cs,fc=fc,ec="white",lw=1))
for j,l in enumerate("ABA"): txt(cx+8+j*cs+cs/2,top+1.5,l,fontsize=7,color="#333")
for i in range(3): txt(cx+7,top-(i+0.5)*cs,f"after {i+1}",fontsize=6.4,color="#333",ha="right")
txt(cx+8+1.5*cs,top-3*cs-2.3,"asked about phase",fontsize=6.4,color="#555")
txt(cx+26.5,50,"diagonal:\nplasticity",ha="left",fontsize=6.8,color=NAVY,linespacing=1.05)
txt(cx+26.5,41.5,"column drop:\nforgetting",ha="left",fontsize=6.8,color=NAVY,linespacing=1.05)
txt(cx,29,"Conflict: keys that got a new\nvalue, asked right after it",ha="left",fontsize=6.8,color="#333",linespacing=1.1)
bw=37; by=18
for x0,f,c,l in [(0,0.55,BLUE,"new"),(0.55,0.42,OR,"old"),(0.97,0.03,"#C8C8C8","")]:
    ax.add_patch(Rectangle((cx+bw*x0,by),bw*f,5,fc=c,ec="white",lw=0.8))
    if l: txt(cx+bw*(x0+f/2),by+2.5,l,fontsize=7.2,color="white",fontweight="bold")
txt(cx,14,"overwrite / stale / other answer",ha="left",fontsize=6.6,color="#333")
txt(cx,10.5,"(schematic split)",ha="left",fontsize=6.2,color="#888",style="italic")
fig.savefig("overview.pdf"); fig.savefig("overview.png",dpi=220)
