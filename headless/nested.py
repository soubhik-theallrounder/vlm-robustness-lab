import glob, json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
files=sorted(glob.glob('emb_seed*.npz'))
E=np.concatenate([np.load(f,allow_pickle=True)['E'] for f in files]); M=np.concatenate([np.load(f,allow_pickle=True)['meta'] for f in files])
E/=np.linalg.norm(E,axis=1,keepdims=True)
clean=(M[:,3]=='blur')&(M[:,4].astype(int)==0); g=M[:,1].astype(int)*1000+M[:,2].astype(int)
GRID=[0.1,1,10,100,1000]; out={}
for t,col,name in [('count',7,'count'),('spatial',8,'side'),('attr',5,'colour'),('attr',6,'shape')]:
  for mode in ['clean','mixed']:
    s=M[:,0]==t; X,y,gg,c=E[s],M[s,col].astype(str),g[s],clean[s]; hit=np.zeros(len(y)); chosen=[]
    for tr,te in GroupKFold(5).split(X,y,gg):
        trm=tr[c[tr]] if mode=='clean' else tr
        best=None
        for C in GRID:
            sc=[]
            for a,b in GroupKFold(3).split(X[trm],y[trm],gg[trm]):
                bc=b[c[trm][b]]  # validate on clean
                sc.append((LogisticRegression(C=C,max_iter=5000).fit(X[trm][a],y[trm][a]).predict(X[trm][bc])==y[trm][bc]).mean())
            if best is None or np.mean(sc)>best[0]: best=(np.mean(sc),C)
        chosen.append(best[1])
        hit[te]=LogisticRegression(C=best[1],max_iter=5000).fit(X[trm],y[trm]).predict(X[te])==y[te]
    pv=M[s,3]; sv=M[s,4].astype(int)
    r={'clean':hit[c].mean(),'perturbed':hit[~c].mean(),'C':chosen}
    for p in ['blur','noise','lowlight','contrast','occlusion','pixelate']:
        r[p]=[hit[(pv==p)&(sv==k)].mean() for k in range(1,5)]
    out[f'{name}/{mode}']=r; print(name,mode,f"clean {r['clean']:.3f} pert {r['perturbed']:.3f} C={chosen}",flush=True)
json.dump(out,open('probe_nested.json','w'),indent=1,default=float)
