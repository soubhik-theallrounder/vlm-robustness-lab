import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.edgecolor':'#9c9c9c','axes.labelcolor':'#191919','text.color':'#191919','xtick.color':'#666666','ytick.color':'#666666','axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
n=json.load(open('probe_nested.json')); r=json.load(open('probe_bootstrap_C1000.json'))
tasks=[('Counting (1\u20134)','count','count',r['count/majority']),('Left / right','side','spatial',r['side/majority'])]
fig,axes=plt.subplots(1,2,figsize=(9.6,3.6),sharey=True)
cols=['#9c9c9c','#257de0','#00b894']; labs=['Prompt scoring','Probe, trained on clean','Probe, trained on clean + damaged']
for ax,(title,k,t,maj) in zip(axes,tasks):
    vals=[[r[f'{t}/prompt_clean'],r[f'{t}/prompt_perturbed']],[n[f'{k}/clean']['clean'],n[f'{k}/clean']['perturbed']],[n[f'{k}/mixed']['clean'],n[f'{k}/mixed']['perturbed']]]
    x=np.arange(2); w=0.26
    for j,(v,c,l) in enumerate(zip(vals,cols,labs)):
        b=ax.bar(x+(j-1)*w,v,w-0.03,color=c,label=l)
        for xi,vi in zip(x+(j-1)*w,v): ax.text(xi,vi+0.015,f'{vi*100:.0f}',ha='center',fontsize=7.5,color='#444')
    ax.axhline(maj,ls='--',lw=1,color='#666',label='Always guess the most common answer')
    ax.set_xticks(x); ax.set_xticklabels(['Clean images','Damaged images']); ax.set_title(title); ax.set_ylim(0,1.05)
axes[0].set_ylabel('Accuracy'); h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=8,loc='lower center',ncol=4)
plt.tight_layout(rect=(0,0.08,1,1)); plt.savefig('fig5_probe.png')
