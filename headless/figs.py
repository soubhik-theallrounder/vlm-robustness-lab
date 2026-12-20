import json, math, glob
from collections import Counter
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

PAL = {'blur':'#257de0','noise':'#f47230','lowlight':'#00b894',
       'contrast':'#f2a600','occlusion':'#ee7fac','pixelate':'#008a17'}
PNAME = {'blur':'Blur','noise':'Noise','lowlight':'Low light',
         'contrast':'Low contrast','occlusion':'Occlusion','pixelate':'Pixelate'}
PERTS = list(PAL)
TASKS = [('attr','Attribute (colour + shape)',1/12),
         ('count','Counting (1\u20134)',1/4),
         ('spatial','Spatial (left / right)',1/2)]

plt.rcParams.update({'font.size':9,'axes.edgecolor':'#9c9c9c','axes.labelcolor':'#191919',
                     'text.color':'#191919','xtick.color':'#666666','ytick.color':'#666666',
                     'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})

d = json.load(open('pooled.json'))
N = d['meta']['pooled_n_per_cell']

def wilson(k,n,z=1.96):
    if not n: return (0,0)
    p=k/n; den=1+z*z/n; c=p+z*z/(2*n); m=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return ((c-m)/den,(c+m)/den)

# ---------- Figure 1: degradation curves ----------
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
for ax,(t,name,chance) in zip(axes, TASKS):
    for p in PERTS:
        acc, lo, hi = [], [], []
        for s in range(5):
            c = d['tasks'][t][p][s]; a = c['k']/c['n']; l,h = wilson(c['k'],c['n'])
            acc.append(a*100); lo.append(l*100); hi.append(h*100)
        x = np.arange(5)
        ax.fill_between(x, lo, hi, color=PAL[p], alpha=0.12, linewidth=0)
        ax.plot(x, acc, color=PAL[p], lw=2, marker='o', ms=4.2, label=PNAME[p])
    ax.axhline(chance*100, ls=(0,(5,4)), lw=1.2, color='#666666')
    ax.text(0.02, chance*100+2.0, 'chance', va='bottom', ha='left', fontsize=7.5, color='#666666')
    ax.set_title(name, fontsize=9.5, pad=7)
    ax.set_xticks(range(5)); ax.set_xticklabels(['clean','1','2','3','4'])
    ax.set_xlabel('severity'); ax.set_ylim(0,104); ax.set_xlim(-0.15,4.15)
    ax.grid(axis='y', color='#e8e8e8', lw=0.8); ax.set_axisbelow(True)
axes[0].set_ylabel('accuracy (%)')
h,l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5,-0.04), fontsize=8.5)
fig.suptitle(f'CLIP ViT-B/32 accuracy under six perturbations  ·  n={N} scenes per cell, 95% Wilson bands',
             fontsize=10, y=1.02)
fig.tight_layout(); fig.savefig('fig1_degradation.png', bbox_inches='tight'); plt.close(fig)

# ---------- preds ----------
preds=[]
for f in sorted(glob.glob('results_seed*.json')): preds += json.load(open(f))['preds']

# ---------- Figure 2: attribute error decomposition ----------
conds = [('lowlight','Low light'),('contrast','Low contrast'),('noise','Noise'),
         ('blur','Blur'),('occlusion','Occlusion'),('pixelate','Pixelate')]
col_only, shp_only, both_w, totals = [], [], [], []
for p,_ in conds:
    rs=[r for r in preds if r['task']=='attr' and r['pert']==p and r['sev']==4]
    w=[r for r in rs if not (r['pred'].split('|')[1]==r['true_color'] and r['pred'].split('|')[2]==r['true_shape'])]
    n=len(rs)
    col_only.append(100*sum(1 for r in w if r['pred'].split('|')[1]!=r['true_color'] and r['pred'].split('|')[2]==r['true_shape'])/n)
    shp_only.append(100*sum(1 for r in w if r['pred'].split('|')[1]==r['true_color'] and r['pred'].split('|')[2]!=r['true_shape'])/n)
    both_w.append(100*sum(1 for r in w if r['pred'].split('|')[1]!=r['true_color'] and r['pred'].split('|')[2]!=r['true_shape'])/n)
    totals.append(100*len(w)/n)
fig, ax = plt.subplots(figsize=(6.6,3.2))
x=np.arange(len(conds)); w=0.62
ax.bar(x, col_only, w, label='colour wrong, shape right', color='#257de0', edgecolor='white', linewidth=1.1)
ax.bar(x, shp_only, w, bottom=col_only, label='shape wrong, colour right', color='#f47230', edgecolor='white', linewidth=1.1)
ax.bar(x, both_w, w, bottom=np.array(col_only)+np.array(shp_only), label='both wrong', color='#ee7fac', edgecolor='white', linewidth=1.1)
for xi,tv in zip(x,totals):
    if tv>1: ax.text(xi, tv+1.5, f'{tv:.0f}%', ha='center', fontsize=8, color='#191919')
ax.set_xticks(x); ax.set_xticklabels([n for _,n in conds], fontsize=8.5)
ax.set_ylabel('error rate (%)'); ax.set_ylim(0,78)
ax.set_title('Attribute errors at severity 4, decomposed', fontsize=10, pad=8)
ax.legend(frameon=False, fontsize=8, loc='upper left')
ax.grid(axis='y', color='#e8e8e8', lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('fig2_error_type.png', bbox_inches='tight'); plt.close(fig)

# ---------- Figure 3: counting prediction distribution ----------
def dist(sel):
    rs=[r for r in preds if r['task']=='count' and sel(r)]
    c=Counter(int(r['pred'].split('|')[-1]) for r in rs); n=len(rs)
    return [100*c.get(k,0)/n for k in (1,2,3,4)]
series=[('ground truth', [100*sum(1 for r in preds if r['task']=='count' and r['sev']==0 and r['true_n']==k)/
                          len([r for r in preds if r['task']=='count' and r['sev']==0]) for k in (1,2,3,4)], '#9c9c9c'),
        ('clean', dist(lambda r: r['sev']==0), '#257de0'),
        ('pixelate sev 2', dist(lambda r: r['pert']=='pixelate' and r['sev']==2), '#008a17'),
        ('occlusion sev 4', dist(lambda r: r['pert']=='occlusion' and r['sev']==4), '#ee7fac')]
fig, ax = plt.subplots(figsize=(6.6,3.2))
x=np.arange(4); w=0.2
for i,(nm,v,c) in enumerate(series):
    ax.bar(x+(i-1.5)*w, v, w*0.9, label=nm, color=c)
ax.set_xticks(x); ax.set_xticklabels(['1','2','3','4'])
ax.set_xlabel('number of objects predicted'); ax.set_ylabel('share of predictions (%)')
ax.set_title('What the model answers on the counting task', fontsize=10, pad=8)
ax.legend(frameon=False, fontsize=8); ax.set_ylim(0,62)
ax.grid(axis='y', color='#e8e8e8', lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('fig3_counting_bias.png', bbox_inches='tight'); plt.close(fig)

# ---------- Figure 4: spatial left-bias ----------
fig, ax = plt.subplots(figsize=(4.4,3.0))
cl=[r for r in preds if r['task']=='spatial' and r['sev']==0]
pe=[r for r in preds if r['task']=='spatial' and r['sev']>0]
vals=[100*sum(1 for r in cl if r['true_side']=='left')/len(cl),
      100*sum(1 for r in cl if r['pred'].split('|')[-1]=='left')/len(cl),
      100*sum(1 for r in pe if r['pred'].split('|')[-1]=='left')/len(pe)]
bars=ax.bar(['ground\ntruth','predicted\n(clean)','predicted\n(perturbed)'], vals, 0.55,
            color=['#9c9c9c','#257de0','#f47230'])
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2, v+1.5, f'{v:.0f}%', ha='center', fontsize=9)
ax.axhline(50, ls=(0,(5,4)), lw=1.2, color='#666666')
ax.set_ylabel('answered "left" (%)'); ax.set_ylim(0,104)
ax.set_title('Spatial task: a fixed "left" prior', fontsize=10, pad=8)
ax.grid(axis='y', color='#e8e8e8', lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('fig4_spatial_bias.png', bbox_inches='tight'); plt.close(fig)
print('figures written')
