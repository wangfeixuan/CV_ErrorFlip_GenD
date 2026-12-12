"""Build vector graphics from the anonymized experiment snapshot."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parent
data=json.loads((root/"plot_data.json").read_text())
figdir=root/"figures"
figdir.mkdir(exist_ok=True)
ink="#132C43"
teal="#00756D"
rust="#B14824"
muted="#53687C"
rule="#D2DEE5"
bg="#F1F5F7"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9.1,"pdf.fonttype":42,
                     "text.color":ink,"axes.labelcolor":ink,"xtick.color":muted,
                     "ytick.color":ink,"axes.spines.top":False,"axes.spines.bottom":False,
                     "axes.spines.left":False,"axes.spines.right":False,
                     "xtick.major.size":0,"ytick.major.size":0})
def save(fig,name):
    fig.savefig(figdir/(name+".pdf"),metadata={"CreationDate":None,"Creator":"AI3143"})
    plt.close(fig)
def key(color,marker,title):
    return Line2D([],[],color=color,marker=marker,markersize=6,lw=0,label=title)
def axis(ax,x):
    ax.set_axisbelow(True)
    ax.grid(axis=x,color=rule,linewidth=.6)
suites=list(data["mixed"].values())
names=["Blur + JPEG","Blur + resize","JPEG + resize"]
fig,ax=plt.subplots(figsize=(7,2.25))
fig.subplots_adjust(left=.114,right=.99,bottom=.176,top=.81)
for row,(mask,a,b) in enumerate(sorted(data["example"],key=lambda m: m[0],reverse=True)):
    ax.plot([row,row],[b,a],color=rule,lw=2.7,zorder=1)
    ax.scatter(row,a,s=42,c=ink if a<.5 else rust,zorder=4)
    ax.scatter(row,b,s=38,c=teal,marker="D",zorder=4)
    ax.annotate(f"{a:.3f}",(row,a),xytext=(0,6) if a>=.5 else (0,-13),textcoords="offset points",ha="center",
                color=ink if a<.5 else rust,weight="bold",fontsize=8.3,bbox=dict(fc="white",ec="none",pad=.45))
    ax.annotate(f"{b:.3f}",(row,b),xytext=(0,-13),textcoords="offset points",ha="center",
                color=teal,fontsize=8.3)
ax.set(ylim=(-.08,.65),xlim=(-.45,5.45),yticks=[0,.25,.5],ylabel="Fake probability")
ax.set_xticks(range(6),["1 & 2","1 & 3","1 & 4","2 & 3","2 & 4","3 & 4"])
ax.axhline(.5,color=rust,linestyle="--",lw=1,zorder=0)
ax.axhspan(.5,.65,facecolor="#FFF3ED",zorder=-2)
fig.legend(handles=[key(ink,'o','Frozen GenD'),key(teal,'D','Mask adapter'),key(rust,'o','False positive')],
           loc='upper center',bbox_to_anchor=(.54,1.025),ncol=3,frameon=False,handletextpad=.05)
fig.text(.55,.008,"Blurred frame pair",ha="center",fontsize=8.5)
save(fig,"example")

# Separate rows make the distinction between model training and frozen re-aggregation explicit.
fig,ax=plt.subplots(figsize=(7,2.25))
ax.set_position([0,0,1,1])
ax.set(xlim=(0,700),ylim=(0,232));ax.axis("off")
def box(x,y,w,a,b,fill=bg):
    ax.add_patch(FancyBboxPatch((x,y),w,62,boxstyle='round,pad=0,rounding_size=6',fc=fill,ec="none"))
    ax.text(x+w/2,y+40,a,fontsize=9.3,fontweight="bold",ha="center",va="center")
    ax.text(x+w/2,y+19,b,fontsize=8.45,color=muted,ha="center",va="center")
def arrow(x,y,end):
    ax.annotate("",(end,y),(x,y),arrowprops=dict(arrowstyle="-|>",color=muted,lw=1.1,shrinkA=1,shrinkB=1))
for y,label,cells in [(133,"A    One degradation type    /    six placements",[
    ("Four face crops","2 clean, 2 blurred"),("Frozen GenD","1,024 features / frame"),("Adapter + head","Train on six masks"),("Mean probability","One video decision")]),
    (18,"B    Two degradation types    /    twelve placements",[
    ("Four face crops","2 clean, 1 of each type"),("Frozen GenD","Same encoder"),("Fixed HDA model","Shared frame scores"),("Switch pooling rule","Mean, entropy, learned")])]:
    ax.text(1,y+78,label,fontsize=9.9,weight="bold",color=teal)
    for i,((a,b),w,x) in enumerate(zip(cells,[147,156,155,167],[0,172,353,533])):
        box(x,y,w,a,b,"#DCF1EC" if (y==133 and i==2) or (y==18 and i==3) else bg)
        if i:arrow(x-24,y+31,x-1)
ax.plot([0,700],[111,111],color=rule,lw=.8)
save(fig,"design")

fig,axes=plt.subplots(1,2,figsize=(7,1.95))
fig.subplots_adjust(left=.10,right=.94,bottom=.14,top=.68,wspace=.53)
for j,(ax,title,bounds,ticks) in enumerate(zip(axes,["Correct at all six positions (%)","Position flips (%)"],[(72,94),(0,23)],[[75,80,85,90],[0,5,10,15,20]])):
    ax.set_title(title,loc="center",weight="bold",fontsize=9.6,pad=8)
    ax.set(xlim=bounds,xticks=ticks,ylim=(-.6,2.6))
    ax.set_yticks([2,1,0],['Blur','JPEG','Resize'])
    axis(ax,"x")
    for y,rec in zip([2,1,0],data["paired"].values()):
        a,b=[rec[k][j+1]*100 for k in ("GenD","Adapter")]
        ax.plot([a,b],[y,y],color=rule,lw=2.4)
        for v,c,m in [(a,ink,"o"),(b,teal,"D")]:
            ax.scatter(v,y,color=c,marker=m,s=36,zorder=4)
            left=v==min(a,b)
            ax.annotate(f"{v:.1f}",(v,y),xytext=(-6 if left else 6,0),textcoords="offset points",
                        ha="right" if left else "left",va="center",color=c,fontsize=8.55)
fig.legend(handles=[key(ink,'o','Frozen GenD'),key(teal,'D','Mask adapter')],loc='upper center',
           bbox_to_anchor=(.52,1.045),ncol=2,frameon=False,handletextpad=.1)
save(fig,"paired")

fig,axes=plt.subplots(1,2,figsize=(7,2.1))
fig.subplots_adjust(left=.164,right=.99,bottom=.25,top=.81,wspace=.12)
for j,(ax,met,title) in enumerate(zip(axes,["mean_mask_accuracy","strict_worst_position_accuracy"],["Mean accuracy","Correct at all 12 positions"])):
    ax.set_title(title,weight="bold",fontsize=10,pad=8)
    ax.set(xlim=(-5.5,11.8),ylim=(-.55,2.72),xticks=[-5,0,5,10])
    ax.set_yticks([2,1,0],names if not j else [""]*3)
    axis(ax,"x")
    ax.axvline(0,color=muted,lw=1,ls="--")
    for y,r in zip([2,1,0],suites):
        v,l,h=np.asarray(r[met])*100
        col=teal if j else ink
        ax.errorbar(v,y,xerr=[[v-l],[h-v]],fmt="o",capsize=3,lw=1.5,color=col,ms=5)
        ax.annotate(f"{v:+.2f}",(v,y),xytext=(4,5),textcoords="offset points",ha='left',fontsize=8.3,color=col,weight='bold')
fig.text(.56,.024,"Learned weighting minus equal weighting (percentage points)",ha="center",fontsize=9)
save(fig,"intervals")

fig,axes=plt.subplots(1,2,figsize=(7,2.06))
fig.subplots_adjust(left=.165,right=.99,bottom=.29,top=.80,wspace=.09)
for j,(ax,idx,title) in enumerate(zip(axes,[3,4],["Missed fakes (%)","False alarms on real videos (%)"])):
    ax.set_title(title,weight="bold",fontsize=9.9,pad=9)
    ax.set(xlim=(-1,26),ylim=(-.56,2.6),xticks=[0,5,10,15,20,25])
    ax.set_yticks([2,1,0],names if not j else [""]*3)
    axis(ax,"x")
    for y,r in zip([2,1,0],suites):
        for method,dy,col in [('uniform',.18,ink),('learned',-.18,teal if j==0 else rust)]:
            v=100*(1-r[method][idx] if not j else r[method][idx])
            ax.barh(y+dy,v,height=.27,color=col)
            ax.text(v+.3,y+dy,f"{v:.1f}",fontsize=8.1,color=col,va='center')
fig.legend(handles=[key(ink,'s','Equal weights'),key(teal,'s','Learned: fewer misses'),key(rust,'s','Learned: more false alarms')],
           loc='lower center',bbox_to_anchor=(.51,-.03),ncol=3,frameon=False,handletextpad=.05,columnspacing=1,fontsize=8.7)
save(fig,"errors")
