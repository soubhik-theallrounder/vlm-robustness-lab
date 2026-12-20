import sys, json, time, math
sys.path.insert(0,'.')
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
from harness import (S, COLORS, CKEYS, SHAPES, TASKS, PERTS, make_scene, draw_scene,
                     perturb, prompt_for, candidates)

MEAN = np.array([0.48145466,0.4578275,0.40821073], dtype=np.float32)
STD  = np.array([0.26862954,0.26130258,0.27577711], dtype=np.float32)

so = ort.SessionOptions(); so.intra_op_num_threads = 2
vis = ort.InferenceSession('m/onnx/vision_model_quantized.onnx', so, providers=['CPUExecutionProvider'])
txt = ort.InferenceSession('m/onnx/text_model_quantized.onnx', so, providers=['CPUExecutionProvider'])
tok = Tokenizer.from_file('m/tokenizer.json').compile()

def norm(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)

def embed_texts():
    keys, texts = [], []
    for c in CKEYS:
        for s in SHAPES:
            keys.append(f"attr|{c}|{s}"); texts.append(prompt_for('attr',c,s))
            for n in (1,2,3,4):
                keys.append(f"count|{c}|{s}|{n}"); texts.append(prompt_for('count',c,s,n))
            for sd in ('left','right'):
                keys.append(f"spatial|{c}|{s}|{sd}"); texts.append(prompt_for('spatial',c,s,sd))
    embs = {}
    encs = [tok.encode(t) for t in texts]
    bylen = {}
    for k,e in zip(keys, encs): bylen.setdefault(len(e.ids), []).append((k,e))
    for L, grp in bylen.items():
        ids = np.array([[*e.ids] for _,e in grp], dtype=np.int64)
        out = txt.run(None, {'input_ids': ids})[0]
        for (k,_), v in zip(grp, norm(out)): embs[k] = v
    return embs

def preprocess(batch):          # list of HxWx3 uint8 RGB
    a = np.stack(batch).astype(np.float32)/255.0
    a = (a - MEAN)/STD
    return np.transpose(a, (0,3,1,2)).copy()

def embed_images(imgs, bs=16):
    outs = []
    for i in range(0, len(imgs), bs):
        px = preprocess(imgs[i:i+bs])
        outs.append(vis.run(None, {'pixel_values': px})[0])
    return norm(np.concatenate(outs))

def run(seed, N):
    temb = TEMB
    res = {'meta':{'model':'Xenova/clip-vit-base-patch32 (q8)','n':N,'seed':seed,
                   'harness':'headless-python','version':1},'tasks':{},'preds':[]}
    for ti,(t,_) in enumerate(TASKS):
        res['tasks'][t] = {p: [{'k':0,'n':0} for _ in range(5)] for p in PERTS}
        for i in range(N):
            sc = make_scene(t, seed*100003 + ti*7919 + i*104729)
            base = draw_scene(sc)
            jobs, imgs = [], []
            for p in PERTS:
                for s in range(5):
                    if s == 0 and p != PERTS[0]: continue
                    jobs.append((p,s)); imgs.append(perturb(base, p, s, seed*977+i))
            E = embed_images(imgs)
            cand = candidates(sc)
            M = np.stack([temb[k] for k,_ in cand])
            truth = np.array([bool(v) for _,v in cand])
            pred = (E @ M.T).argmax(axis=1)
            for (p,s), pi in zip(jobs, pred):
                c = res['tasks'][t][p][s]; c['n'] += 1; c['k'] += int(truth[pi])
                res['preds'].append({'task':t,'pert':p,'sev':s,'pred':cand[pi][0],
                                     'true_color':sc['color'],'true_shape':sc['shape'],
                                     'true_n':sc['n'],'true_side':sc['side']})
        c0 = res['tasks'][t][PERTS[0]][0]
        for p in PERTS[1:]: res['tasks'][t][p][0] = dict(c0)
    return res

if __name__ == '__main__':
    t0 = time.time(); TEMB = embed_texts()
    print(f"text embeddings: {len(TEMB)} in {time.time()-t0:.1f}s", flush=True)
    N = int(sys.argv[1]); seeds = [int(x) for x in sys.argv[2:]]
    for sd in seeds:
        t1 = time.time(); r = run(sd, N)
        json.dump(r, open(f'results_seed{sd}.json','w'), indent=1)
        cl = r['tasks']['attr']['blur'][0]
        print(f"seed {sd}: {time.time()-t1:.0f}s  attr clean {100*cl['k']/cl['n']:.0f}%", flush=True)
