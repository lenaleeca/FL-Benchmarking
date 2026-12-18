"""Figure 3: within-network fidelity recovery and leave-site-out transportability (shared minus local AUC and Brier
score, with paired 95% CIs) for FL-HistAgg and centralised XGBoost at every site. Values are those of
Supplementary Table 2. Writes figure3_auc_forest.png/.pdf and figure3_brier_forest.png/.pdf to the current folder.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FLc="#6A61C6"; CENTc="#C07D2A"
# (task,site): {AUC:{WN:(fl,cent), LSO:(fl,cent)}, BRIER:{...}}  each entry (val,lo,hi)
D={
("Sepsis","Site 1"):{"AUC":{"WN":((0.001,-0.002,0.004),(0.001,-0.002,0.004)),"LSO":((0.001,-0.003,0.006),(0.001,-0.003,0.006))},
                      "BRIER":{"WN":((-0.002,-0.005,0.001),(-0.001,-0.004,0.002)),"LSO":((0.000,-0.005,0.004),(-0.001,-0.005,0.003))}},
("Sepsis","Site 2"):{"AUC":{"WN":((0.002,-0.002,0.007),(-0.066,-0.093,-0.041)),"LSO":((0.004,-0.001,0.009),(-0.089,-0.122,-0.058))},
                      "BRIER":{"WN":((0.000,-0.006,0.007),(0.172,0.155,0.186)),"LSO":((-0.004,-0.009,0.002),(0.172,0.155,0.186))}},
("Sepsis","Site 3"):{"AUC":{"WN":((0.004,-0.001,0.010),(-0.083,-0.112,-0.059)),"LSO":((0.002,-0.005,0.010),(-0.111,-0.146,-0.074))},
                      "BRIER":{"WN":((-0.005,-0.009,-0.001),(0.201,0.188,0.213)),"LSO":((0.072,0.060,0.083),(0.201,0.188,0.212))}},
("Sepsis","Site 4"):{"AUC":{"WN":((0.018,0.005,0.035),(-0.158,-0.226,-0.094)),"LSO":((-0.077,-0.137,-0.019),(-0.175,-0.254,-0.102))},
                      "BRIER":{"WN":((-0.020,-0.035,-0.007),(0.242,0.209,0.271)),"LSO":((0.240,0.207,0.270),(0.242,0.209,0.271))}},
("AMI","Site 1"):{"AUC":{"WN":((0.000,-0.005,0.006),(-0.008,-0.021,0.004)),"LSO":((-0.072,-0.100,-0.047),(-0.026,-0.044,-0.009))},
                   "BRIER":{"WN":((0.001,-0.004,0.006),(0.020,0.009,0.030)),"LSO":((0.116,0.101,0.128),(0.088,0.076,0.099))}},
("AMI","Site 2"):{"AUC":{"WN":((-0.004,-0.031,0.021),(0.010,-0.029,0.046)),"LSO":((-0.056,-0.114,0.001),(-0.001,-0.046,0.041))},
                   "BRIER":{"WN":((-0.006,-0.017,0.005),(0.075,0.052,0.098)),"LSO":((0.149,0.123,0.174),(0.114,0.087,0.138))}},
("AMI","Site 3"):{"AUC":{"WN":((-0.029,-0.090,0.028),(-0.106,-0.225,-0.004)),"LSO":((-0.114,-0.262,0.012),(-0.129,-0.258,-0.009))},
                   "BRIER":{"WN":((-0.004,-0.023,0.018),(0.078,0.023,0.141)),"LSO":((0.030,-0.001,0.062),(0.059,0.020,0.105))}},
("AMI","Site 4"):{"AUC":{"WN":((0.003,-0.026,0.031),(-0.038,-0.094,0.016)),"LSO":((-0.109,-0.194,-0.029),(-0.023,-0.064,0.018))},
                   "BRIER":{"WN":((0.000,-0.017,0.017),(0.047,0.016,0.076)),"LSO":((0.049,0.008,0.088),(0.051,0.021,0.076))}},
("AMI","Site 5"):{"AUC":{"WN":((-0.017,-0.040,0.005),(-0.077,-0.126,-0.032)),"LSO":((-0.084,-0.145,-0.029),(-0.073,-0.132,-0.022))},
                   "BRIER":{"WN":((0.004,-0.009,0.016),(0.128,0.090,0.166)),"LSO":((0.092,0.061,0.125),(0.153,0.116,0.193))}},
("AMI","Site 6"):{"AUC":{"WN":((0.002,-0.029,0.032),(-0.012,-0.052,0.025)),"LSO":((-0.088,-0.165,-0.016),(-0.023,-0.068,0.019))},
                   "BRIER":{"WN":((-0.007,-0.026,0.010),(0.001,-0.016,0.021)),"LSO":((0.055,0.027,0.086),(0.010,-0.010,0.031))}},
("Diabetes","Site A"):{"AUC":{"WN":((0.002,-0.002,0.006),(0.003,-0.002,0.008)),"LSO":((-0.003,-0.009,0.003),(-0.003,-0.009,0.004))},
                        "BRIER":{"WN":((-0.008,-0.011,-0.005),(-0.006,-0.009,-0.003)),"LSO":((0.000,-0.003,0.003),(0.005,0.001,0.008))}},
("Diabetes","Site B"):{"AUC":{"WN":((0.001,-0.006,0.008),(0.002,-0.005,0.009)),"LSO":((-0.006,-0.016,0.004),(-0.006,-0.016,0.004))},
                        "BRIER":{"WN":((0.001,-0.002,0.004),(0.004,0.000,0.009)),"LSO":((0.011,0.004,0.017),(0.010,0.004,0.016))}},
("Diabetes","Site C"):{"AUC":{"WN":((-0.001,-0.008,0.006),(0.001,-0.007,0.008)),"LSO":((-0.003,-0.013,0.006),(-0.003,-0.012,0.007))},
                        "BRIER":{"WN":((0.000,-0.003,0.003),(0.002,-0.002,0.005)),"LSO":((0.003,-0.001,0.008),(0.006,0.001,0.010))}},
}
order=[("Sepsis",["Site 1","Site 2","Site 3","Site 4"]),("AMI",["Site 1","Site 2","Site 3","Site 4","Site 5","Site 6"]),("Diabetes",["Site A","Site B","Site C"])]
def add_direction_arrows(ax, better_side, y=-0.1, color="#C0392B",
                         fontsize=9, gap=0.012, max_len=0.2):
    xlo, xhi = ax.get_xlim()
    f0 = (0.0 - xlo) / (xhi - xlo)                 # axes-fraction of x=0
    f0 = min(max(f0, 0.0), 1.0)
    Ll = max(0.0, min(max_len, f0 - gap - 0.02))          # left arrow length
    Lr = max(0.0, min(max_len, (1 - f0) - gap - 0.02))    # right arrow length
    tr = ax.transAxes
    ap = dict(arrowstyle="-|>", color=color, lw=2)

    if Ll > 0.02:                                   # left-pointing arrow
        ax.annotate("", xy=(f0 - gap - Ll, y), xytext=(f0 - gap, y),
                    xycoords=tr, textcoords=tr, arrowprops=ap, annotation_clip=False)
    if Lr > 0.02:                                   # right-pointing arrow
        ax.annotate("", xy=(f0 + gap + Lr, y), xytext=(f0 + gap, y),
                    xycoords=tr, textcoords=tr, arrowprops=ap, annotation_clip=False)

    left_label  = "Shared better       " if better_side == "left"  else "Shared worse"
    right_label = "Shared worse"  if better_side == "left"  else "Shared better"
    if Ll > 0.02:
        ax.text(f0 - gap - Ll/2, y - 0.02, left_label, transform=tr,
                ha="center", va="top", color=color, fontsize=fontsize, clip_on=False)
    if Lr > 0.02:
        ax.text(f0 + gap + Lr/2, y - 0.02, right_label, transform=tr,
                ha="center", va="top", color=color, fontsize=fontsize, clip_on=False)

def build(metric, xlabel, xlim, note, fname, better_side):
    rows=[]; ypos=[]; ylab=[]; spans={}; y=0.0
    for t,ss in order:
        start=y
        for s in ss: rows.append((t,s)); ypos.append(y); ylab.append(s); y+=1
        spans[t]=(start,y-1); y+=0.8
    ymax=y
    ypos=[ymax-1-p for p in ypos]
    for t in list(spans): a,b=spans[t]; spans[t]=(ymax-1-b,ymax-1-a)
    fig,axes=plt.subplots(1,2,figsize=(12,7.4),sharey=True)
    off=0.16
    for ax,setting in zip(axes,["WN","LSO"]):
        for i,(t,s) in enumerate(rows):
            fl,ce=D[(t,s)][metric][setting]; yy=ypos[i]
            ax.errorbar(fl[0],yy+off,xerr=[[fl[0]-fl[1]],[fl[2]-fl[0]]],fmt='o',color=FLc,ms=5,capsize=2.5,lw=1.3,ecolor=FLc,zorder=3)
            ax.errorbar(ce[0],yy-off,xerr=[[ce[0]-ce[1]],[ce[2]-ce[0]]],fmt='s',color=CENTc,ms=5,capsize=2.5,lw=1.3,ecolor=CENTc,zorder=3)
        ax.axvline(0,color="#444",lw=1,ls=(0,(4,3)),zorder=1)
        ax.axvspan(-0.01,0.01,color="#EAF1F8",alpha=0.6,zorder=0)
        ax.set_xlim(*xlim); ax.set_ylim(-0.6,ymax-0.4)
        ax.set_yticks(ypos); ax.set_yticklabels(ylab,fontsize=9)
        ax.tick_params(axis='x',labelsize=9); ax.set_xlabel(xlabel,fontsize=10)
        ax.spines[['top','right']].set_visible(False)
        for t,(lo,hi) in spans.items():
            ax.text(xlim[0]+0.012*(xlim[1]-xlim[0]),(lo+hi)/2,t,rotation=90,va='center',ha='center',fontsize=10.5,fontweight='bold',color="#333")
        add_direction_arrows(ax, better_side)  # <-- add arrows to each panel
    axes[0].set_title("Fidelity recovery  (site-contributing)",fontsize=12,fontweight='bold',pad=8)
    axes[1].set_title("Fidelity transportability  (site-withheld)",fontsize=12,fontweight='bold',pad=8)
    axes[0].annotate(note,xy=(0,ymax-0.5),xytext=(0.012*(xlim[1]-xlim[0]),ymax-0.15),fontsize=8,color="#444",va='top')
    leg=[Line2D([0],[0],marker='o',color='w',markerfacecolor=FLc,markersize=8,label='FL-HistAgg \u2212 local'),
         Line2D([0],[0],marker='s',color='w',markerfacecolor=CENTc,markersize=8,label='Centralised \u2212 local')]
    fig.legend(handles=leg,loc='upper center',ncol=2,frameon=False,fontsize=10,bbox_to_anchor=(0.5,0.98))
    plt.tight_layout(rect=[0,0,1,0.945])
    plt.savefig(fname+".png",dpi=200,bbox_inches='tight'); plt.savefig(fname+".pdf",bbox_inches='tight'); plt.close()
    print("saved",fname)

build("AUC","AUC difference  (shared \u2212 local)",(-0.29,0.08),
      " ","figure3_auc_forest", better_side="right")
build("BRIER","Brier difference (shared \u2212 local)",(-0.06,0.30),
      " ","figure3_brier_forest", better_side="left")