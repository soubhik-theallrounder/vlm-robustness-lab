import sys, numpy as np
sys.path.insert(0,'.')
from harness import TASKS, make_scene, draw_scene
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
ti=[t for t,_ in TASKS].index('count'); X=[];y=[];g=[]
for seed in range(1,13):
  for i in range(32):
    sc=make_scene('count', seed*100003+ti*7919+i*104729); im=np.asarray(draw_scene(sc)).astype(int)
    bg=np.median(im.reshape(-1,im.shape[-1]),axis=0); fg=(np.abs(im-bg).sum(-1)>30)
    X.append([fg.mean()]); y.append(sc['n']); g.append(seed*1000+i)
X=np.array(X);y=np.array(y);g=np.array(g)
p=cross_val_predict(LogisticRegression(C=1000,max_iter=5000),(X-X.mean())/X.std(),y,groups=g,cv=GroupKFold(5))
print('area-only count accuracy',(p==y).mean(), 'n',len(y))
for n in sorted(set(y)): print(n, X[y==n].mean().round(4), X[y==n].std().round(4))
