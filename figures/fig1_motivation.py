"""Conceptual motivation figure. Curves are illustrative, not experimental data."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures' / 'fig1_motivation.pdf'
NAVY, BLUE, TEAL, RED, GRAY = '#263e53', '#487ba6', '#28877d', '#bf535d', '#667583'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
    'axes.labelsize':10, 'pdf.fonttype':42, 'ps.fonttype':42,
    'text.color':NAVY, 'axes.labelcolor':GRAY})
fig = plt.figure(figsize=(10.8,3.65), facecolor='white')
lefts, widths = [0.065,0.392,0.715], [0.255,0.255,0.265]
for i,title in enumerate(['Observational ambiguity','Anomaly absorption','Verification-guided intervention']):
    fig.text(lefts[i],.94,f'({chr(97+i)})',fontsize=11,weight='bold',va='top',color=TEAL)
    fig.text(lefts[i]+.030,.94,title,fontsize=10.3,weight='bold',va='top')

def chart(left,width,ylabel,xlabel):
    ax=fig.add_axes([left,.30,width,.53])
    ax.set(xlim=(0,1),ylim=(0,1),xticks=[],yticks=[],xlabel=xlabel,ylabel=ylabel)
    ax.xaxis.labelpad=7
    ax.yaxis.labelpad=8
    for name,spine in ax.spines.items():
        spine.set_visible(name in ('left','bottom'))
        spine.set_color('#c5cfd8')
        spine.set_linewidth(.85)
    return ax

ax=chart(lefts[0],widths[0],'Observed value','Time')
t=np.arange(11)
x=[.15,.21,.13,.20,.76,.82,.79,.87,.80,.85,.81]
ax.set_xlim(-.35,10.35)
ax.axvspan(4,10.35,color='#fbf2e6',zorder=0)
ax.axvline(4,color=GRAY,lw=.9,ls=(0,(3,3)))
ax.plot(t,x,color=BLUE,lw=2,marker='o',ms=3.5)
ax.text(7,.97,'Shared observations',ha='center',va='top',color=GRAY,fontsize=9)
for y,label,action,color in [(.145,'Benign change','Adapt',TEAL),(.065,'Persistent fault','Retain sensitivity',RED)]:
    fig.text(lefts[0],y,label,color=color,fontsize=9,va='center')
    fig.text(lefts[0]+widths[0]*.50,y,action,color=color,fontsize=9,ha='left',va='center')
    ax.annotate('',xy=(.46,(y-.30)/.53),xytext=(.39,(y-.30)/.53),xycoords='axes fraction',arrowprops=dict(arrowstyle='-|>',color=color,lw=1),annotation_clip=False)

ax=chart(lefts[1],widths[1],'Illustrative level','Event time')
u=np.linspace(0,1,9)
score=[.92,.88,.80,.69,.60,.49,.40,.32,.27]
contam=[.08,.12,.20,.30,.41,.52,.62,.70,.77]
ax.set_xlim(-.035,1.035)
ax.axvspan(.12,1.035,color='#f0f4f8',zorder=0)
ax.axvline(.12,color=GRAY,lw=.9,ls=(0,(3,3)))
l1,=ax.plot(u,score,color=RED,lw=2,marker='o',ms=3.5,label='Anomaly score')
l2,=ax.plot(u,contam,color=BLUE,lw=2,marker='s',ms=3.3,label='Memory contamination')
ax.text(.60,.97,'Persistent event',ha='center',va='top',color=GRAY,fontsize=9)
legend_ax=fig.add_axes([lefts[1],.015,widths[1],.18])
legend_ax.axis('off')
legend_ax.legend(handles=[l1,l2],loc='center left',frameon=False,fontsize=9,handlelength=2.1,labelspacing=.8,borderaxespad=0)

ax=fig.add_axes([lefts[2],.065,widths[2],.765])
ax.set(xlim=(0,1),ylim=(0,1))
ax.axis('off')
box_texts=[]
def box(x,y,w,h,label,face,edge,size=9.5,weight='normal'):
    patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.022',facecolor=face,edgecolor=edge,linewidth=1)
    ax.add_patch(patch)
    text=ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size,color=edge,weight=weight,linespacing=1.35)
    box_texts.append((patch,text))
def arrow(start,end):
    ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='-|>',color=GRAY,lw=1.15,shrinkA=3,shrinkB=3,mutation_scale=10))
ax.text(.5,.965,'Reference memory',ha='center',va='top',fontsize=10,weight='bold')
for i,label in enumerate('NNNAA'):
    normal=label=='N'
    box(.16+i*.14,.765,.12,.115,label,'#eaf5f1' if normal else '#fcf0f0',TEAL if normal else RED,size=10,weight='bold')
box(.15,.425,.70,.19,'Externally verified\nanomaly','#f0f4f8',NAVY,weight='bold')
arrow((.50,.755),(.50,.625))
box(.01,.025,.455,.235,'Block similar\nfuture writes','#fffafa',RED,size=9)
box(.535,.025,.455,.235,'Remove similar\nstored entries','#fffafa',RED,size=9)
arrow((.36,.415),(.235,.27))
arrow((.64,.415),(.765,.27))
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
for patch,text in box_texts:
    outer=patch.get_window_extent(renderer)
    inner=text.get_window_extent(renderer)
    if not (outer.x0+3<=inner.x0 and inner.x1<=outer.x1-3 and outer.y0+3<=inner.y0 and inner.y1<=outer.y1-3):
        raise ValueError(f'Text does not fit: {text.get_text()!r}')
fig.savefig(OUT,bbox_inches='tight',pad_inches=.10)
fig.savefig(OUT.with_suffix('.png'),dpi=240,bbox_inches='tight',pad_inches=.10)
print('Saved PDF and PNG; all box labels fit.')

