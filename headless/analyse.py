import json, sys, math, glob
from collections import defaultdict

PERTS=['blur','noise','lowlight','contrast','occlusion','pixelate']
PNAME={'blur':'Blur','noise':'Noise','lowlight':'Low light','contrast':'Low contrast','occlusion':'Occlusion','pixelate':'Pixelate'}
TASKS=[('attr','Attribute (colour + shape)',1/12),('count','Counting (1-4)',1/4),('spatial','Spatial (left/right)',1/2)]
LV={'blur':[0,2,4,8,14],'noise':[0,20,40,70,110],'lowlight':[1,.6,.35,.18,.08],
    'contrast':[1,.6,.35,.18,.08],'occlusion':[0,.1,.2,.35,.5],'pixelate':[224,64,32,16,8]}

def wilson(k,n,z=1.96):
    if not n: return (0.0,0.0)
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); m=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return ((c-m)/d,(c+m)/d)

files=sorted(glob.glob('results_seed*.json'))
if not files: sys.exit('no results files')
pool={t:{p:[{'k':0,'n':0} for _ in range(5)] for p in PERTS} for t,_,_ in TASKS}
seeds=[]
for f in files:
    j=json.load(open(f)); seeds.append(j['meta']['seed'])
    for t,_,_ in TASKS:
        for p in PERTS:
            for s in range(5):
                c=j['tasks'][t][p][s]
                pool[t][p][s]['k']+=c['k']; pool[t][p][s]['n']+=c['n']

out={'meta':{'model':json.load(open(files[0]))['meta']['model'],
             'seeds':seeds,'scenes_per_seed':json.load(open(files[0]))['meta']['n'],
             'pooled_n_per_cell':pool['attr']['blur'][4]['n'],'version':1},'tasks':pool}
json.dump(out,open('pooled.json','w'),indent=1)

print(f"seeds={seeds}  pooled n per cell={pool['attr']['blur'][4]['n']}\n")
for t,tname,chance in TASKS:
    cl=pool[t]['blur'][0]; clean=cl['k']/cl['n']; lo,hi=wilson(cl['k'],cl['n'])
    print(f"=== {tname} | chance {chance*100:.1f}% | clean {clean*100:.1f}% [{lo*100:.1f}-{hi*100:.1f}] n={cl['n']}")
    print(f"{'perturbation':<14}"+''.join(f"{('sev'+str(s)):>18}" for s in range(1,5)))
    rows=[]
    for p in PERTS:
        cells=[]
        for s in range(1,5):
            c=pool[t][p][s]; a=c['k']/c['n']; l,h=wilson(c['k'],c['n'])
            cells.append(f"{a*100:5.1f} [{l*100:4.1f}-{h*100:4.1f}]")
        sev4=pool[t][p][4]; rows.append((sev4['k']/sev4['n'],p))
        print(f"{PNAME[p]:<14}"+''.join(f"{c:>18}" for c in cells))
    rows.sort()
    print(f"  worst@sev4: {PNAME[rows[0][1]]} {rows[0][0]*100:.1f}%   best@sev4: {PNAME[rows[-1][1]]} {rows[-1][0]*100:.1f}%")
    # below chance?
    below=[(PNAME[p],pool[t][p][4]['k']/pool[t][p][4]['n']) for p in PERTS if pool[t][p][4]['k']/pool[t][p][4]['n'] < chance]
    if below: print(f"  below chance at sev4: {', '.join(f'{n} {a*100:.1f}%' for n,a in below)}")
    print()
