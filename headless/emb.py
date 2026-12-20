import sys, json, time, numpy as np
sys.path.insert(0,'.')
exec(open('run.py').read().split("if __name__")[0])   # loads vis, txt, tok, embed_texts, embed_images
from harness import TASKS, PERTS, make_scene, draw_scene, perturb, candidates
TEMB = embed_texts()
N = int(sys.argv[1]); seeds=[int(x) for x in sys.argv[2:]]
for seed in seeds:
    t0=time.time(); rows=[]; E_all=[]
    for ti,(t,_) in enumerate(TASKS):
        for i in range(N):
            sc = make_scene(t, seed*100003 + ti*7919 + i*104729)
            base = draw_scene(sc)
            jobs, imgs = [], []
            for p in PERTS:
                for s in range(5):
                    if s==0 and p!=PERTS[0]: continue
                    jobs.append((p,s)); imgs.append(perturb(base,p,s,seed*977+i))
            E = embed_images(imgs)
            cand = candidates(sc)
            M = np.stack([TEMB[k] for k,_ in cand]); truth=np.array([bool(v) for _,v in cand])
            pred = (E@M.T).argmax(1)
            for (p,s),e,pi in zip(jobs,E,pred):
                rows.append((t,seed,i,p,s,sc['color'],sc['shape'],sc['n'],sc['side'] or '',int(truth[pi])))
                E_all.append(e)
    E_all=np.stack(E_all).astype(np.float32)
    meta=np.array(rows,dtype=object)
    np.savez_compressed(f'emb_seed{seed}.npz', E=E_all, meta=meta)
    print(f'seed {seed}: {len(rows)} embeddings, {time.time()-t0:.0f}s', flush=True)
